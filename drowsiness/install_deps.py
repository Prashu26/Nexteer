import subprocess
import sys
import os

def install_package(package):
    print(f"\nInstalling {package}...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", package])
        print(f"Successfully installed {package}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error installing {package}: {e}")
        return False

def main():
    # First upgrade pip
    print("Upgrading pip...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    
    # Install packages one by one
    packages = [
        "opencv-python>=4.5.0",
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "cmake",  # Required for dlib
        "dlib>=19.22.0",
        "face-recognition>=1.3.0",
        "winsound; sys_platform=='win32'"  # Use winsound instead of playsound on Windows
    ]
    
    for package in packages:
        if not install_package(package):
            print(f"Failed to install {package}. Continuing with next package...")
    
    print("\nInstallation complete!")

if __name__ == "__main__":
    main()
