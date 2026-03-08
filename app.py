from flask import Flask, render_template, request, jsonify, send_file
from generate import fetch_weather, weather_to_matrix, sample_eigenvalues, generate_image, API_KEY, OUTPUT_DIR
from datetime import datetime
from pathlib import Path
import json
import traceback

app = Flask(__name__, template_folder="templates", static_folder="static")

GALLERY_FILE = OUTPUT_DIR / "gallery.json"

def load_gallery():
    """Load gallery metadata."""
    if GALLERY_FILE.exists():
        with open(GALLERY_FILE, 'r') as f:
            return json.load(f)
    return []

def save_gallery(gallery):
    """Save gallery metadata."""
    with open(GALLERY_FILE, 'w') as f:
        json.dump(gallery, f, indent=2)

# Serve output images
@app.route("/output/<filename>")
def serve_output(filename):
    """Serve images from output directory."""
    file_path = OUTPUT_DIR / filename
    if file_path.exists():
        return send_file(file_path, mimetype="image/png")
    return "Not found", 404

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/gallery")
def get_gallery():
    """Get gallery of recent images."""
    gallery = load_gallery()
    return jsonify(gallery[-10:])  # Last 10 images

@app.route("/api/generate", methods=["POST"])
def generate():
    """Generate artwork for a given city."""
    try:
        data = request.get_json()
        city = data.get("city", "Paris").strip()

        if not city:
            return jsonify({"error": "City name required"}), 400

        # Fetch weather
        weather = fetch_weather(city, API_KEY)

        # Build matrix and sample eigenvalues
        matrix, var_indices, weather_values = weather_to_matrix(weather, mdim=5)
        eigenvalues = sample_eigenvalues(
            matrix, var_indices,
            n_samples=100_000, r=20,
            weather_values=weather_values
        )

        # Generate image
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_name = f"eigenvalues_{timestamp}.png"
        image_path = OUTPUT_DIR / image_name
        generate_image(eigenvalues, weather, image_path)

        # Save metadata
        data_path = OUTPUT_DIR / f"weather_{timestamp}.json"
        with open(data_path, 'w') as f:
            json.dump({
                "weather": weather,
                "weather_values": weather_values,
                "timestamp": timestamp
            }, f, indent=2, default=str)

        # Update gallery
        gallery = load_gallery()
        gallery.append({
            "image": image_name,
            "city": weather.get("name", city),
            "temp": weather["main"]["temp"],
            "description": weather["weather"][0]["description"],
            "timestamp": datetime.now().isoformat()
        })
        save_gallery(gallery)

        return jsonify({
            "success": True,
            "image": f"output/{image_name}",
            "city": weather.get("name", city),
            "temp": weather["main"]["temp"],
            "description": weather["weather"][0]["description"],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

    except Exception as e:
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=False, port=5000)
