# Neural Network on ESP32

This project ports a neural network implementation to run on an ESP32 microcontroller.

## Prerequisites

1. Install PlatformIO (one of these options):
   - PlatformIO IDE (based on VSCode)
   - PlatformIO Core CLI

## Building and Uploading

### Using PlatformIO IDE (recommended)

1. Open PlatformIO IDE
2. Click "Open Project" and select this folder (`esp32_port`)
3. Click the "Build" button (checkmark icon) to compile
4. Connect your ESP32 to your computer via USB
5. Click the "Upload" button (right arrow icon) to upload to ESP32

### Using PlatformIO CLI

1. Navigate to this project directory
```
cd /home/zerone/Documents/MM_AI/Research/NN_Test/esp32_port
```

2. Build the project
```
pio run
```

3. Upload to ESP32 (make sure it's connected via USB)
```
pio run --target upload
```

4. Monitor serial output
```
pio device monitor
```

## Hardware Requirements

- ESP32 development board (ESP32-WROOM, ESP32-WROVER, or similar)
- USB cable for programming

## Neural Network Parameters

The example implementation creates a neural network with:
- 4 input neurons
- 2 hidden layers with 6 neurons each
- 2 output neurons

You can modify these parameters in the `main.cpp` file to suit your needs.

## Memory Considerations

ESP32 has limited RAM (around 520KB), so be cautious with large neural networks. If you encounter memory issues:

1. Reduce the size of your neural network
2. Consider using fixed-point arithmetic instead of floating-point
3. Optimize your matrix operations
