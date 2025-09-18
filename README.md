# Pose Studio - AI Character Pose Manipulation

A powerful tool for detecting, modifying, and generating character poses using advanced AI models. Transform character poses programmatically while maintaining high-quality output and transparency support.

## Features

- **Pose Detection**: Automatic pose extraction using OpenPose
- **Pose Modification**: Programmatic pose adjustments (victory pose, raised arms, crossed arms, custom poses)
- **High-Resolution Generation**: 2048px base resolution with upscaling support
- **Transparency Support**: Full PNG transparency preservation throughout pipeline
- **Backdrop Integration**: Automatic character compositing with background images
- **Custom Pose Descriptions**: Natural language pose input ("hands on hips", "pointing forward", etc.)
- **User-Friendly GUI**: Complete visual interface with progress tracking

## System Requirements

### Hardware
- **GPU**: NVIDIA GPU with CUDA support
- **VRAM**: Minimum 8GB (16GB+ recommended for 2048px generation)
- **RAM**: 16GB+ system memory recommended
- **Storage**: 10GB+ free space for models

### Software
- **OS**: Linux/Ubuntu (tested), Windows (should work)
- **Python**: 3.10+ (tested on 3.10.12)
- **CUDA**: 12.8+ (for optimal performance)

## Installation

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/pose-studio.git
cd pose-studio
```

### 2. Create Virtual Environment
```bash
python -m venv pose_studio_env
source pose_studio_env/bin/activate  # Linux/Mac
# or
pose_studio_env\Scripts\activate  # Windows
```

### 3. Install PyTorch with CUDA Support
```bash
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

### 4. Install Requirements
```bash
pip install -r requirements.txt
```

## Usage

### GUI Application
```bash
python pose_studio.py
```

### Basic Workflow
1. **Initialize Models**: Click "Initialize AI Models" (one-time setup)
2. **Select Input**: Browse for your character image (PNG/JPG)
3. **Choose Pose**: Select preset pose or create custom description
4. **Set Style**: Describe appearance changes (optional)
5. **Add Backdrop**: Select background image (optional)
6. **Generate**: Click "Generate Pose" and wait for results

### Command Line Usage
```python
from pose_studio import PoseManipulator

# Initialize
manipulator = PoseManipulator(target_resolution=2048)

# Extract and modify pose
pose_image, keypoints, prepared_image, has_transparency = manipulator.extract_pose_keypoints("input.png")
modified_keypoints = manipulator.modify_pose(keypoints, "victory_pose")

# Generate result
result = manipulator.pose_guided_generation(
    prepared_image,
    modified_pose_image, 
    "Person in confident victory pose",
    "output.png"
)
```

## Pose Modification Options

### Preset Poses
- **Victory Pose**: V-shaped arms raised up
- **Raised Arms**: Arms raised in celebration
- **Crossed Arms**: Arms crossed confidently
- **Original**: Maintain existing pose

### Custom Poses
Describe any pose in natural language:
- "hands on hips"
- "pointing forward"
- "saluting"
- "thumbs up"
- "peace sign"
- "seated on ground"

## Technical Architecture

### Core Components
- **OpenPose Detection**: Pose keypoint extraction
- **Qwen-Image-Edit**: High-quality image generation
- **Pose Manipulation**: Programmatic keypoint modification
- **Transparency Handling**: PNG alpha channel preservation
- **Backdrop Compositing**: Automatic background integration

### Pipeline Flow
```
Input Image → Pose Detection → Pose Modification → AI Generation → Backdrop Integration → Final Output
```

## Performance Notes

### GPU Memory Usage
- **2048px generation**: ~12-16GB VRAM
- **1024px generation**: ~6-8GB VRAM
- **Model loading**: ~4-6GB VRAM

### Generation Times (RTX PRO 6000)
- **Pose detection**: <1 second
- **2048px generation**: 30-60 seconds
- **Backdrop integration**: <5 seconds

## Troubleshooting

### Common Issues

**CUDA out of memory**
- Reduce target resolution in settings
- Close other GPU applications
- Restart application to clear VRAM

**Models fail to load**
- Check CUDA installation
- Verify internet connection for model downloads
- Ensure sufficient disk space

**Poor pose detection**
- Use high-contrast images
- Ensure clear character visibility
- Avoid heavily cropped images

### Error Messages
- `RuntimeError: CUDA out of memory`: Reduce resolution or restart
- `ImportError: No module named 'torch'`: Reinstall PyTorch with CUDA
- `FileNotFoundError`: Check file paths and permissions

## Development

### Project Structure
```
pose-studio/
├── pose_studio.py          # Main GUI application
├── requirements.txt        # Dependencies
├── README.md              # Documentation
└── examples/              # Sample images and outputs
```

### Contributing
1. Fork repository
2. Create feature branch
3. Test thoroughly with different image types
4. Submit pull request with clear description

## Limitations

- Requires NVIDIA GPU with substantial VRAM
- Best results with clear, well-lit character images
- Custom pose descriptions rely on AI interpretation
- Processing time scales with output resolution

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- **OpenPose**: Pose detection technology
- **Qwen-Image-Edit**: Image generation model
- **Diffusers**: Model pipeline framework
- **ControlNet Auxiliary**: Pose preprocessing tools

## Support

For issues, feature requests, or questions:
- Open GitHub issue with detailed description
- Include system specifications and error logs
- Provide sample images when relevant (ensure appropriate content)

---

**Note**: This tool is designed for creative and professional use. Ensure compliance with applicable laws and platform guidelines when generating or sharing content.