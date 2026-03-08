import http.server
import socketserver
from pathlib import Path
import os

PORT = 8000

os.chdir(Path(__file__).parent)

Handler = http.server.SimpleHTTPRequestHandler

with socketserver.TCPServer(("", PORT), Handler) as httpd:
    print(f"Serving at http://localhost:{PORT}")
    print("Press Ctrl+C to stop")
    httpd.serve_forever()
