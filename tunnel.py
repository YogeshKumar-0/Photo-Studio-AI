from pyngrok import ngrok
import time
import sys

# Port of your FastAPI app
PORT = 8000

try:
    print(f"--- Starting ngrok tunnel on port {PORT} ---")
    public_url = ngrok.connect(PORT).public_url
    print(f"\n🚀 SUCCESS!")
    print(f"Public URL: {public_url}")
    print(f"\nKeep this window open to maintain the connection.")
    print(f"Press Ctrl+C to stop the tunnel.\n")
    
    # Keep the script running
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\n--- Tunnel stopped ---")
    sys.exit(0)
except Exception as e:
    print(f"\n❌ Error: {e}")
    sys.exit(1)
