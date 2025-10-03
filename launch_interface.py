"""
Smart Interface Launcher
Automatically launches the best available interface for stock forecasting
"""

import sys
import os

def check_gradio():
    """Check if Gradio is available"""
    try:
        import gradio as gr
        return True
    except ImportError:
        return False

def launch_gradio_interface():
    """Launch Gradio interface"""
    print("🚀 Launching Gradio interface...")
    from app.gradio_app import main
    main()

def launch_web_interface():
    """Launch simple web interface"""
    print("🌐 Launching simple web interface...")
    from app.simple_web_interface import run_server
    run_server(port=8080)

def launch_console_interface():
    """Launch console interface"""
    print("💻 Launching console interface...")
    from app.gradio_app import create_simple_interface
    create_simple_interface()

def main():
    """Main launcher function"""
    print("=" * 60)
    print("📈 STOCK PRICE FORECASTING SYSTEM LAUNCHER")
    print("=" * 60)
    
    # Check system capabilities
    print("🔍 Checking system capabilities...")
    
    has_gradio = check_gradio()
    
    print(f"   Gradio: {'✅ Available' if has_gradio else '❌ Not available'}")
    print(f"   Web Server: ✅ Available")
    print(f"   Console: ✅ Available")
    
    # Choose interface
    if len(sys.argv) > 1:
        interface_type = sys.argv[1].lower()
    else:
        print(f"\n🎯 Available interfaces:")
        interfaces = []
        
        if has_gradio:
            interfaces.append("1. Gradio (Recommended)")
        
        interfaces.extend([
            "2. Web Interface (HTML)",
            "3. Console Interface"
        ])
        
        for interface in interfaces:
            print(f"   {interface}")
        
        try:
            choice = input(f"\nSelect interface (1-{len(interfaces)}): ").strip()
            
            if has_gradio and choice == "1":
                interface_type = "gradio"
            elif choice == "2" or (not has_gradio and choice == "1"):
                interface_type = "web"
            elif choice == "3" or (not has_gradio and choice == "2"):
                interface_type = "console"
            else:
                print("Invalid choice. Using default interface.")
                interface_type = "auto"
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            return
    
    # Launch selected interface
    print(f"\n🚀 Starting interface...")
    print("-" * 40)
    
    try:
        if interface_type == "gradio" and has_gradio:
            launch_gradio_interface()
        elif interface_type == "web":
            launch_web_interface()
        elif interface_type == "console":
            launch_console_interface()
        else:
            # Auto-select best available
            if has_gradio:
                launch_gradio_interface()
            else:
                launch_web_interface()
                
    except KeyboardInterrupt:
        print("\n👋 Interface stopped by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ Error launching interface: {str(e)}")
        print("💡 Try running with a different interface:")
        print("   python launch_interface.py web")
        print("   python launch_interface.py console")

if __name__ == "__main__":
    main()
