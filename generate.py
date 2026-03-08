# weathee.art
from dotenv import load_dotenv
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend to avoid crashes in server
import matplotlib.pyplot as plt
import requests
from datetime import datetime, timedelta
from pathlib import Path
import json
import os

# python3 generate.py
# python3 serve.py

# Load .env from local directory
load_dotenv(Path(__file__).parent / ".env")

API_KEY = os.getenv("OPENWEATHER_API_KEY")
CITY = "Paris"
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def fetch_weather(city: str, api_key: str) -> dict:
    """Fetch current weather from OpenWeatherMap API."""
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    response = requests.get(url)
    response.raise_for_status()
    return response.json()


def weather_to_matrix(weather: dict, mdim: int = 5) -> tuple[np.ndarray, tuple, dict]:
    """
    Convert weather data to a matrix with variable positions.
    Returns: (matrix, var_indices, weather_values)
    """
    temp = weather["main"]["temp"]
    pressure = weather["main"]["pressure"]
    humidity = weather["main"]["humidity"]
    wind_speed = weather["wind"]["speed"]
    clouds = weather["clouds"]["all"]

    # Normalize to [-1, 1] or [0, 1]
    t = (temp - 15) / 25 
    p = (pressure - 1013) / 50 
    h = humidity / 100 
    w = min(wind_speed / 20, 1)
    c = clouds / 100

    weather_values = {
        "temp": temp, "pressure": pressure, "humidity": humidity,
        "wind_speed": wind_speed, "clouds": clouds,
        "normalized": {"t": t, "p": p, "h": h, "w": w, "c": c}
    }

    population = np.array([0.33, 1., -1., 1j, -1j, 0.05, -0.05, t, p])

    np.random.seed(int(temp * 100 + pressure) % 2**31)
    matrix = np.random.choice(population, (mdim, mdim)) + 0.j

    idx1 = int(h * (mdim - 1))
    idx2 = int(w * (mdim - 1))
    col1 = int(c * (mdim - 1))
    col2 = (col1 + 2) % mdim

    var_indices = (np.array([idx1, idx2]), np.array([col1, col2]))

    return matrix, var_indices, weather_values


def sample_eigenvalues(matrix: np.ndarray, var_indices: tuple,
                       n_samples: int, r: float, weather_values: dict) -> np.ndarray:
    """Sample eigenvalues using weather-influenced distribution."""
    mdim = matrix.shape[0]
    n_vars = len(var_indices[0])
    eigenvalues = np.zeros((n_samples, mdim), dtype=np.complex128)

    norm = weather_values["normalized"]

    sigma = r * (0.2 + 0.3 * norm["w"])
    center = r * norm["t"] * 0.3

    for i in range(n_samples):
        A = matrix.copy().astype(complex)
        vars_sampled = np.random.normal(center, sigma, n_vars)
        A[var_indices] = vars_sampled
        eigenvalues[i] = np.linalg.eigvals(A)

    return eigenvalues


def generate_image(eigenvalues: np.ndarray, weather: dict,
                   output_path: Path, figsize: tuple = (14, 14), dpi: int = 200):
    """Generate and save the eigenvalue plot."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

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
        s=0.05,
        alpha=0.8,
        linewidths=0
    )

    ax.set_aspect('equal', 'box')
    ax.set_xlim([-8, 8])
    ax.set_ylim([-8, 8])
    ax.axis('off')

    city = weather.get("name", "Unknown")
    temp = weather["main"]["temp"]
    desc = weather["weather"][0]["description"]

    # Get local time in the city (using timezone offset from API)
    tz_offset = weather.get("timezone", 0)  # seconds
    local_time = datetime.now() + timedelta(seconds=tz_offset)
    timestamp = local_time.strftime("%Y-%m-%d %H:%M")

    fig.text(0.02, 0.02, f"{city} • {temp:.1f}°C • {desc}",
             fontsize=16, color=point_color, alpha=0.7,
             transform=fig.transFigure)
    fig.text(0.98, 0.02, timestamp,
             fontsize=16, color=point_color, alpha=0.7,
             ha='right', transform=fig.transFigure)

    plt.savefig(output_path, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)

    return output_path


def generate_html(image_name: str, weather: dict):
    """Generate the HTML page."""
    city = weather.get("name", "Unknown")
    temp = weather["main"]["temp"]
    desc = weather["weather"][0]["description"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    html = f"""<!DOCTYPE html>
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
    </style>
</head>
<body>
    <div class="container">
        <h1>METEOROLOGICAL.ART</h1>
        <img src="output/{image_name}" alt="Eigenvalue art" class="artwork">
        <p class="info">{timestamp}</p>
        <p class="weather">{city} — {temp:.1f}°C — {desc}</p>
    </div>
    <script>
        // Auto-refresh every 5 minutes
        setTimeout(() => location.reload(), 5 * 60 * 1000);
    </script>
</body>
</html>"""

    html_path = Path(__file__).parent / "index.html"
    html_path.write_text(html)
    return html_path


def main():
    """Main generation pipeline."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Fetching weather for {CITY}...")

    try:
        weather = fetch_weather(CITY, API_KEY)
    except Exception as e:
        print(f"Error fetching weather: {e}")
        print("Using mock data...")
        weather = {
            "name": CITY,
            "main": {"temp": 18.5, "pressure": 1015, "humidity": 65},
            "wind": {"speed": 3.5},
            "clouds": {"all": 40},
            "weather": [{"description": "partly cloudy"}]
        }

    print(f"  Temperature: {weather['main']['temp']:.1f}°C")
    print(f"  Pressure: {weather['main']['pressure']} hPa")
    print(f"  Humidity: {weather['main']['humidity']}%")
    print(f"  Wind: {weather['wind']['speed']} m/s")

    print("Building matrix from weather data...")
    matrix, var_indices, weather_values = weather_to_matrix(weather, mdim=5)

    print("Computing eigenvalues (100k samples)...")
    eigenvalues = sample_eigenvalues(matrix, var_indices,
                                     n_samples=100_000, r=20,
                                     weather_values=weather_values)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_name = f"eigenvalues_{timestamp}.png"
    image_path = OUTPUT_DIR / image_name

    print(f"Generating image: {image_path}")
    generate_image(eigenvalues, weather, image_path)

    print("Updating HTML...")
    generate_html(image_name, weather)

    latest_path = OUTPUT_DIR / "latest.png"
    import shutil
    shutil.copy(image_path, latest_path)

    print(f"Done! Open index.html to view.")

    data_path = OUTPUT_DIR / f"weather_{timestamp}.json"
    with open(data_path, 'w') as f:
        json.dump({
            "weather": weather,
            "weather_values": weather_values,
            "timestamp": timestamp
        }, f, indent=2, default=str)


if __name__ == "__main__":
    main()
