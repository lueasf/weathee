import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from http.server import HTTPServer, SimpleHTTPRequestHandler
from datetime import datetime
from pathlib import Path
import io
import base64
import json
import requests
import threading
import time
import os

API_KEY = os.getenv("OPENWEATHER_API_KEY")
CITY = "Paris"
N_SAMPLES = 50_000
UPDATE_INTERVAL = 1.0

current_image_b64 = ""
current_weather = None
last_weather_fetch = 0
WEATHER_CACHE_SECONDS = 60


def fetch_weather(city: str, api_key: str) -> dict:
    """Fetch current weather from OpenWeatherMap API."""
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    response = requests.get(url, timeout=5)
    response.raise_for_status()
    return response.json()


def get_simulated_weather() -> dict:
    """Generate fake weather based on time of day."""
    now = datetime.now()
    hour = now.hour + now.minute / 60

    temp_base = 12 + 8 * np.sin((hour - 5) * np.pi / 12)
    temp = temp_base + np.sin(now.second * 0.1) * 2
    pressure = 1013 + 10 * np.sin(hour * np.pi / 12)
    humidity = 70 - 20 * np.sin((hour - 5) * np.pi / 12)
    wind = 3 + 5 * abs(np.sin(hour * np.pi / 6))
    clouds = 30 + 40 * np.sin(hour * np.pi / 8)

    return {
        "name": f"{CITY} (simulated)",
        "main": {"temp": temp, "pressure": pressure, "humidity": humidity},
        "wind": {"speed": wind},
        "clouds": {"all": max(0, min(100, clouds))},
        "weather": [{"description": "simulated data"}]
    }


def get_weather() -> dict:
    """Get weather, with caching. Falls back to simulation if API fails."""
    global current_weather, last_weather_fetch

    now = time.time()
    if current_weather is None or (now - last_weather_fetch) > WEATHER_CACHE_SECONDS:
        try:
            current_weather = fetch_weather(CITY, API_KEY)
            last_weather_fetch = now
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Weather updated: {current_weather['main']['temp']:.1f}°C")
        except Exception as e:
            current_weather = get_simulated_weather()
            last_weather_fetch = now
            if "401" in str(e):
                print(f"[{datetime.now().strftime('%H:%M:%S')}] API key not active yet, using simulated weather")
            else:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Weather fetch failed, using simulated data")
    return current_weather


def weather_to_matrix(weather: dict, mdim: int = 5, time_seed: float = None):
    """Convert weather data to a matrix with variable positions."""
    temp = weather["main"]["temp"]
    pressure = weather["main"]["pressure"]
    humidity = weather["main"]["humidity"]
    wind_speed = weather["wind"]["speed"]
    clouds = weather["clouds"]["all"]

    t = (temp - 15) / 25
    p = (pressure - 1013) / 50
    h = humidity / 100
    w = min(wind_speed / 20, 1)
    c = clouds / 100

    weather_values = {"t": t, "p": p, "h": h, "w": w, "c": c}

    if time_seed is None:
        time_seed = time.time()

    seed = int((temp * 100 + pressure + time_seed * 10) % 2**31)
    np.random.seed(seed)

    population = np.array([0., 1., -1., 1j, -1j, 0.5, -0.5, t, p, h*1j])
    matrix = np.random.choice(population, (mdim, mdim)) + 0.j

    idx1 = int(h * (mdim - 1))
    idx2 = int(w * (mdim - 1))
    col1 = int(c * (mdim - 1))
    col2 = (col1 + 2) % mdim

    var_indices = (np.array([idx1, idx2]), np.array([col1, col2]))

    return matrix, var_indices, weather_values


def sample_eigenvalues(matrix, var_indices, n_samples, r, weather_values):
    """Sample eigenvalues using weather-influenced distribution."""
    mdim = matrix.shape[0]
    n_vars = len(var_indices[0])
    eigenvalues = np.zeros((n_samples, mdim), dtype=np.complex128)

    sigma = r * (0.2 + 0.3 * weather_values["w"])
    center = r * weather_values["t"] * 0.3

    for i in range(n_samples):
        A = matrix.copy().astype(complex)
        vars_sampled = np.random.normal(center, sigma, n_vars)
        A[var_indices] = vars_sampled
        eigenvalues[i] = np.linalg.eigvals(A)

    return eigenvalues


def generate_image_b64(eigenvalues, weather) -> str:
    """Generate image and return as base64."""
    fig, ax = plt.subplots(figsize=(8, 8), dpi=100)

    hour = datetime.now().hour
    if 6 <= hour < 18:
        bg_color = "#f4f0e8"
        point_color = "#383b3e"
    else:
        bg_color = "#1a1a2e"
        point_color = "#e8e4dc"

    fig.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    ax.scatter(
        np.real(eigenvalues.flatten()),
        np.imag(eigenvalues.flatten()),
        c=point_color,
        s=0.03,
        alpha=0.9,
        linewidths=0
    )

    ax.set_aspect('equal', 'box')
    ax.set_xlim([-8, 8])
    ax.set_ylim([-8, 8])
    ax.axis('off')

    buf = io.BytesIO()
    plt.savefig(buf, format='png', facecolor=bg_color, bbox_inches='tight', pad_inches=0)
    plt.close(fig)

    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def generation_loop():
    """Background thread that continuously generates new images."""
    global current_image_b64

    frame = 0
    while True:
        try:
            weather = get_weather()

            matrix, var_indices, weather_values = weather_to_matrix(
                weather, mdim=5, time_seed=frame * 0.1
            )

            eigenvalues = sample_eigenvalues(
                matrix, var_indices,
                n_samples=N_SAMPLES, r=20,
                weather_values=weather_values
            )

            current_image_b64 = generate_image_b64(eigenvalues, weather)
            frame += 1

            if frame % 10 == 0:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Frame {frame} generated")

        except Exception as e:
            print(f"Generation error: {e}")

        time.sleep(UPDATE_INTERVAL)


def get_html():
    """Generate the HTML page with embedded image."""
    weather = get_weather()
    city = weather.get("name", "Unknown")
    temp = weather["main"]["temp"]
    desc = weather["weather"][0]["description"]
    timestamp = datetime.now().strftime("%H:%M:%S")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>meteorological.art</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            background: #0a0a0a;
            font-family: 'Courier New', monospace;
            color: #888;
        }}
        .container {{
            text-align: center;
            padding: 2rem;
        }}
        h1 {{
            font-size: 1rem;
            font-weight: normal;
            letter-spacing: 0.3em;
            margin-bottom: 2rem;
            color: #555;
        }}
        .artwork {{
            max-width: 90vmin;
            max-height: 90vmin;
            border-radius: 4px;
            transition: opacity 0.3s ease;
        }}
        .info {{
            margin-top: 2rem;
            font-size: 0.75rem;
            color: #444;
        }}
        .weather {{
            margin-top: 0.5rem;
            font-size: 0.7rem;
            color: #333;
        }}
        .live {{
            display: inline-block;
            width: 8px;
            height: 8px;
            background: #e74c3c;
            border-radius: 50%;
            margin-right: 8px;
            animation: pulse 1s infinite;
        }}
        @keyframes pulse {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.5; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1><span class="live"></span>METEOROLOGICAL.ART</h1>
        <img id="artwork" src="/image" alt="Eigenvalue art" class="artwork">
        <p class="info" id="time">{timestamp}</p>
        <p class="weather">{city} — {temp:.1f}°C — {desc}</p>
    </div>
    <script>
        const img = document.getElementById('artwork');
        const timeEl = document.getElementById('time');

        async function refresh() {{
            try {{
                // Add timestamp to prevent caching
                const newSrc = '/image?' + Date.now();

                // Preload
                const preload = new Image();
                preload.onload = () => {{
                    img.src = preload.src;
                    timeEl.textContent = new Date().toLocaleTimeString();
                }};
                preload.src = newSrc;
            }} catch(e) {{
                console.error(e);
            }}
        }}

        // Refresh every second
        setInterval(refresh, 1000);
    </script>
</body>
</html>"""


class RealtimeHandler(SimpleHTTPRequestHandler):
    """Custom handler for real-time serving."""

    def do_GET(self):
        if self.path == '/' or self.path == '/index.html':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(get_html().encode())

        elif self.path.startswith('/image'):
            self.send_response(200)
            self.send_header('Content-type', 'image/png')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.end_headers()
            if current_image_b64:
                self.wfile.write(base64.b64decode(current_image_b64))

        else:
            super().do_GET()

    def log_message(self, format, *args):
        pass  # Suppress access logs


def main():
    port = 8000

    print(f"""
╔══════════════════════════════════════════╗
║       METEOROLOGICAL.ART - REALTIME      ║
╠══════════════════════════════════════════╣
║  Server: http://localhost:{port}            ║
║  Updates: every {UPDATE_INTERVAL}s                      ║
║  Samples: {N_SAMPLES:,} per frame               ║
╚══════════════════════════════════════════╝
    """)

    gen_thread = threading.Thread(target=generation_loop, daemon=True)
    gen_thread.start()

    while not current_image_b64:
        time.sleep(0.1)
    print("Ready!\n")

    server = HTTPServer(('', port), RealtimeHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
