"""
Run the Document Intelligence Streamlit UI.

Usage:
    python run_ui.py              # Normal start
    python run_ui.py --port 8080  # Custom port
    python run_ui.py --dev        # Development mode (auto-reload)

After starting, open: http://localhost:8501
"""

import subprocess
import sys
import argparse
from pathlib import Path


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Document Intelligence Streamlit UI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run_ui.py                    # Start UI on default port 8501
    python run_ui.py --port 8080        # Use custom port
    python run_ui.py --dev              # Development mode with auto-reload
    python run_ui.py --browser          # Auto-open browser
        """
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Port to run on (default: 8501)"
    )
    
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Host to bind to (default: localhost)"
    )
    
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Development mode - auto reload on file changes"
    )
    
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Automatically open browser"
    )
    
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Don't open browser automatically"
    )
    
    return parser.parse_args()


def check_dependencies():
    """Check if required packages are installed."""
    missing = []
    
    try:
        import streamlit
    except ImportError:
        missing.append("streamlit")
    
    try:
        import torch
    except ImportError:
        missing.append("torch")
    
    try:
        import transformers
    except ImportError:
        missing.append("transformers")
    
    if missing:
        print("❌ Missing dependencies:")
        for pkg in missing:
            print(f"   - {pkg}")
        print("\n💡 Install with:")
        print("   pip install -r requirements.txt")
        sys.exit(1)
    
    print("✅ All dependencies found")


def main():
    """Main entry point."""
    args = parse_args()
    
    # Get the app path
    app_path = Path(__file__).parent / "ui" / "app.py"
    
    if not app_path.exists():
        print(f"❌ App not found at: {app_path}")
        print("   Make sure ui/app.py exists")
        sys.exit(1)
    
    print("\n" + "=" * 50)
    print("🔗 DOCUMENT INTELLIGENCE UI")
    print("=" * 50)
    
    # Check dependencies
    check_dependencies()
    
    # Build streamlit command
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(app_path),
        "--server.port", str(args.port),
        "--server.address", args.host,
        "--browser.gatherUsageStats", "false",
        "--theme.primaryColor", "#667eea",
    ]
    
    # Browser settings
    if args.no_browser:
        cmd.extend(["--server.headless", "true"])
    elif args.browser:
        cmd.extend(["--server.headless", "false"])
    
    # Development mode
    if args.dev:
        cmd.extend(["--server.runOnSave", "true"])
        print("🔄 Development mode: Auto-reload enabled")
    
    print(f"\n🌐 Starting server...")
    print(f"   URL: http://{args.host}:{args.port}")
    print(f"   App: {app_path}")
    print("\n📚 Press Ctrl+C to stop\n")
    print("=" * 50 + "\n")
    
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down...")
        sys.exit(0)


if __name__ == "__main__":
    main()