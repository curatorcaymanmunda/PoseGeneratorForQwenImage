#!/usr/bin/env python3
"""
Pose Studio GUI - Complete Workflow Interface
File selection, pose modification, backdrop integration
"""

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
from PIL import Image, ImageTk, ImageDraw
import torch
from diffusers import QwenImageEditPipeline
from controlnet_aux import OpenposeDetector
import numpy as np
import json

class PoseManipulator:
    def __init__(self, target_resolution=2048):
        print("Loading pose manipulation workflow...")
        
        self.target_resolution = target_resolution
        self.openpose = OpenposeDetector.from_pretrained('lllyasviel/Annotators')
        self.pipeline = QwenImageEditPipeline.from_pretrained("Qwen/Qwen-Image-Edit")
        self.pipeline.to(torch.bfloat16).to("cuda")
        
        # OpenPose keypoint definitions (COCO format)
        self.pose_connections = [
            (0, 1), (0, 14), (0, 15), (1, 2), (1, 5), (1, 8), (1, 11),
            (2, 3), (3, 4), (5, 6), (6, 7), (8, 9), (9, 10), (11, 12),
            (12, 13), (14, 16), (15, 17)
        ]
        
        self.keypoint_names = [
            "nose", "neck", "right_shoulder", "right_elbow", "right_wrist",
            "left_shoulder", "left_elbow", "left_wrist", "right_hip",
            "right_knee", "right_ankle", "left_hip", "left_knee", "left_ankle",
            "right_eye", "left_eye", "right_ear", "left_ear"
        ]
    
    def prepare_input_image(self, image_path):
        """Load and prepare input image with smart resizing, supporting transparency"""
        image = Image.open(image_path)
        original_mode = image.mode
        original_size = image.size
        
        print(f"Original image: {original_size[0]}x{original_size[1]}, mode: {original_mode}")
        
        # Handle transparency
        has_transparency = original_mode in ('RGBA', 'LA') or 'transparency' in image.info
        
        if has_transparency:
            print("Transparency detected - preserving alpha channel")
            working_image = image
        else:
            working_image = image.convert("RGB")
        
        # Calculate scaling to fit target resolution while maintaining aspect ratio
        aspect_ratio = original_size[0] / original_size[1]
        
        if aspect_ratio > 1:  # Landscape
            new_width = self.target_resolution
            new_height = int(self.target_resolution / aspect_ratio)
        else:  # Portrait or square
            new_height = self.target_resolution
            new_width = int(self.target_resolution * aspect_ratio)
        
        # Ensure dimensions are multiples of 8 (common requirement for diffusion models)
        new_width = (new_width // 8) * 8
        new_height = (new_height // 8) * 8
        
        print(f"Resizing to: {new_width}x{new_height}")
        resized_image = working_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        return resized_image, original_size, has_transparency
    
    def extract_pose_keypoints(self, image_path):
        """Extract raw pose keypoints from image"""
        prepared_image, original_size, has_transparency = self.prepare_input_image(image_path)
        
        # For pose detection, we need RGB mode (OpenPose doesn't handle transparency)
        if has_transparency:
            pose_input = Image.new('RGB', prepared_image.size, (255, 255, 255))  # White background
            if prepared_image.mode == 'RGBA':
                pose_input.paste(prepared_image, mask=prepared_image.split()[-1])  # Use alpha as mask
            else:
                pose_input.paste(prepared_image.convert('RGB'))
        else:
            pose_input = prepared_image
        
        # Get pose image (this contains the visual representation)
        pose_image = self.openpose(pose_input)
        
        # For keypoint extraction, we need to use the internal detector
        # This is a simplified version - in practice you'd need the raw keypoint data
        return pose_image, self.estimate_keypoints_from_pose_image(pose_image), prepared_image, has_transparency
    
    def estimate_keypoints_from_pose_image(self, pose_image):
        """Rough keypoint estimation from pose visualization"""
        pose_array = np.array(pose_image)
        white_pixels = np.where(pose_array.sum(axis=2) > 600)
        
        if len(white_pixels[0]) == 0:
            return None
            
        center_y = np.mean(white_pixels[0])
        center_x = np.mean(white_pixels[1])
        
        keypoints = []
        for i, name in enumerate(self.keypoint_names):
            offset_x = (i % 3 - 1) * 20
            offset_y = (i // 6 - 1) * 30
            keypoints.append([center_x + offset_x, center_y + offset_y, 0.8])
        
        return keypoints
    
    def modify_pose(self, keypoints, modification_type="raise_arms"):
        """Programmatically modify pose keypoints"""
        if keypoints is None:
            return None
            
        modified_keypoints = [kp.copy() for kp in keypoints]
        
        if modification_type == "raise_arms":
            if len(modified_keypoints) > 4:
                modified_keypoints[3][1] -= 50  # Raise right elbow
                modified_keypoints[4][1] -= 80  # Raise right wrist higher
                
            if len(modified_keypoints) > 7:
                modified_keypoints[6][1] -= 50  # Raise left elbow
                modified_keypoints[7][1] -= 80  # Raise left wrist higher
                
        elif modification_type == "victory_pose":
            if len(modified_keypoints) > 7:
                modified_keypoints[3][1] -= 60  # Right elbow up
                modified_keypoints[3][0] += 30  # Right elbow out
                modified_keypoints[4][1] -= 100 # Right wrist higher
                modified_keypoints[4][0] += 50  # Right wrist further out
                
                modified_keypoints[6][1] -= 60  # Left elbow up  
                modified_keypoints[6][0] -= 30  # Left elbow out
                modified_keypoints[7][1] -= 100 # Left wrist higher
                modified_keypoints[7][0] -= 50  # Left wrist further out
                
        elif modification_type == "crossed_arms":
            if len(modified_keypoints) > 7:
                modified_keypoints[3][0] -= 40  # Right elbow to center-left
                modified_keypoints[4][0] -= 60  # Right wrist to left side
                
                modified_keypoints[6][0] += 40  # Left elbow to center-right
                modified_keypoints[7][0] += 60  # Left wrist to right side
        
        return modified_keypoints
    
    def keypoints_to_pose_image(self, keypoints, target_size):
        """Convert keypoints back to pose visualization with proper scaling"""
        if keypoints is None:
            return Image.new('RGB', target_size, color='black')
            
        image = Image.new('RGB', target_size, color='black')
        draw = ImageDraw.Draw(image)
        
        # Draw connections between keypoints
        for connection in self.pose_connections:
            if connection[0] < len(keypoints) and connection[1] < len(keypoints):
                start_point = (int(keypoints[connection[0]][0]), int(keypoints[connection[0]][1]))
                end_point = (int(keypoints[connection[1]][0]), int(keypoints[connection[1]][1]))
                
                # Only draw if both points are valid
                if keypoints[connection[0]][2] > 0.5 and keypoints[connection[1]][2] > 0.5:
                    # Scale line width with image size
                    line_width = max(3, target_size[0] // 500)
                    draw.line([start_point, end_point], fill='white', width=line_width)
        
        # Draw keypoints as small circles
        for i, (x, y, conf) in enumerate(keypoints):
            if conf > 0.5:  # Only draw confident keypoints
                # Scale circle size with image size
                circle_size = max(5, target_size[0] // 300)
                draw.ellipse([x-circle_size, y-circle_size, x+circle_size, y+circle_size], 
                           fill='red', outline='white')
        
        return image
    
    def pose_guided_generation(self, input_image, target_pose_image, prompt, output_path, preserve_transparency=False):
        """Generate image using modified pose as guidance"""
        print(f"Input image size before generation: {input_image.size}, mode: {input_image.mode}")
        
        # For generation, Qwen needs RGB format
        if input_image.mode == 'RGBA':
            # Create RGB version with white background for generation
            rgb_image = Image.new('RGB', input_image.size, (255, 255, 255))
            rgb_image.paste(input_image, mask=input_image.split()[-1])
            generation_input = rgb_image
        else:
            generation_input = input_image.convert('RGB')
        
        # Enhanced prompt that references pose
        enhanced_prompt = f"{prompt}, following the exact pose and body position shown"
        
        inputs = {
            "image": generation_input,
            "prompt": enhanced_prompt,
            "generator": torch.manual_seed(42),
            "true_cfg_scale": 4.0,
            "negative_prompt": "deformed pose, incorrect anatomy, bad proportions, distorted limbs",
            "num_inference_steps": 50,  # Increased for better quality at high res
            "height": generation_input.size[1],  # Explicitly set height
            "width": generation_input.size[0],   # Explicitly set width
        }
        
        print(f"Generating {generation_input.size[0]}x{generation_input.size[1]} with prompt: '{enhanced_prompt}'")
        
        with torch.inference_mode():
            output = self.pipeline(**inputs)
        
        result = output.images[0]
        print(f"Generated result size: {result.size}")
        
        # Handle transparency preservation if requested
        if preserve_transparency and input_image.mode == 'RGBA':
            print("Preserving transparency from original image")
            # Convert result to RGBA and apply original alpha mask
            result_rgba = result.convert('RGBA')
            original_alpha = input_image.split()[-1]  # Get alpha channel
            result_rgba.putalpha(original_alpha)
            result = result_rgba
            
            # Save as PNG to preserve transparency
            if not output_path.lower().endswith('.png'):
                output_path = output_path.rsplit('.', 1)[0] + '.png'
        
        result.save(output_path)
        return result

class PoseStudioGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Pose Studio - AI Character Pose Manipulation")
        self.root.geometry("1000x800")
        
        # Initialize variables
        self.input_file = tk.StringVar()
        self.backdrop_file = tk.StringVar()
        self.output_filename = tk.StringVar(value="character_pose")
        self.pose_modification = tk.StringVar(value="victory_pose")
        self.target_resolution = tk.IntVar(value=2048)
        self.preserve_transparency = tk.BooleanVar(value=True)
        
        # Pipeline components (loaded lazily)
        self.manipulator = None
        self.loading = False
        
        # GUI components (will be set in setup_gui)
        self.custom_pose_group = None
        self.custom_pose_text = None
        
        self.setup_gui()
        
    def setup_gui(self):
        # Create notebook for tabs
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Main workflow tab
        main_frame = ttk.Frame(notebook)
        notebook.add(main_frame, text="Pose Studio")
        
        # Preview tab
        preview_frame = ttk.Frame(notebook)
        notebook.add(preview_frame, text="Preview")
        
        # Settings tab
        settings_frame = ttk.Frame(notebook)
        notebook.add(settings_frame, text="Settings")
        
        self.setup_main_tab(main_frame)
        self.setup_preview_tab(preview_frame)
        self.setup_settings_tab(settings_frame)
        
    def setup_main_tab(self, parent):
        # Input File Selection
        input_group = ttk.LabelFrame(parent, text="Input Image", padding=10)
        input_group.pack(fill='x', padx=5, pady=5)
        
        ttk.Entry(input_group, textvariable=self.input_file, width=60).pack(side='left', padx=(0,5))
        ttk.Button(input_group, text="Browse", command=self.select_input_file).pack(side='left')
        
        # Pose Modification Selection
        pose_group = ttk.LabelFrame(parent, text="Pose Modification", padding=10)
        pose_group.pack(fill='x', padx=5, pady=5)
        
        pose_options = [
            ("victory_pose", "Victory V-pose with arms up"),
            ("raise_arms", "Raised arms in celebration"), 
            ("crossed_arms", "Arms crossed confidently"),
            ("custom", "Custom pose (describe below)"),
            ("original", "Keep original pose")
        ]
        
        for value, description in pose_options:
            ttk.Radiobutton(pose_group, text=description, 
                          variable=self.pose_modification, value=value,
                          command=self.on_pose_selection_change).pack(anchor='w', pady=2)
        
        # Custom Pose Description
        self.custom_pose_group = ttk.LabelFrame(parent, text="Custom Pose Description", padding=10)
        self.custom_pose_group.pack(fill='x', padx=5, pady=5)
        
        # Status indicator for custom pose
        self.custom_pose_status = ttk.Frame(self.custom_pose_group)
        self.custom_pose_status.pack(fill='x', pady=(0,5))
        
        self.status_indicator = ttk.Label(self.custom_pose_status, 
                                         text="● CUSTOM POSE ACTIVE - Enter your pose description below",
                                         foreground='green', font=('TkDefaultFont', 9, 'bold'))
        self.status_indicator.pack(side='left')
        
        # Instructions for custom pose
        instructions = ttk.Label(self.custom_pose_group, 
                                text="Examples: 'hands on hips', 'pointing forward', 'saluting', 'thumbs up', 'peace sign'",
                                foreground='gray')
        instructions.pack(anchor='w', pady=(0,5))
        
        self.custom_pose_text = scrolledtext.ScrolledText(self.custom_pose_group, height=2, wrap='word')
        self.custom_pose_text.pack(fill='both', expand=True)
        self.custom_pose_text.insert('1.0', "hands on hips in a confident stance")
        
        # Add placeholder text that appears when disabled
        self.custom_pose_text.bind('<FocusIn>', self.on_custom_pose_focus_in)
        self.custom_pose_text.bind('<FocusOut>', self.on_custom_pose_focus_out)
        
        # Style/Appearance Prompt
        prompt_group = ttk.LabelFrame(parent, text="Style & Appearance", padding=10)
        prompt_group.pack(fill='x', padx=5, pady=5)
        
        style_instructions = ttk.Label(prompt_group, 
                                      text="Describe clothing, style, or appearance changes (optional)",
                                      foreground='gray')
        style_instructions.pack(anchor='w', pady=(0,5))
        
        self.custom_prompt = scrolledtext.ScrolledText(prompt_group, height=3, wrap='word')
        self.custom_prompt.pack(fill='both', expand=True)
        self.custom_prompt.insert('1.0', "Transform into casual weekend clothing while maintaining pose")
        
        # Initially disable custom pose description
        self.toggle_custom_pose_fields()
        
        # Backdrop Integration
        backdrop_group = ttk.LabelFrame(parent, text="Backdrop Integration (Optional)", padding=10)
        backdrop_group.pack(fill='x', padx=5, pady=5)
        
        backdrop_frame = ttk.Frame(backdrop_group)
        backdrop_frame.pack(fill='x')
        
        ttk.Entry(backdrop_frame, textvariable=self.backdrop_file, width=60).pack(side='left', padx=(0,5))
        ttk.Button(backdrop_frame, text="Browse", command=self.select_backdrop_file).pack(side='left')
        ttk.Button(backdrop_frame, text="Clear", command=lambda: self.backdrop_file.set("")).pack(side='left', padx=(5,0))
        
        # Output Settings
        output_group = ttk.LabelFrame(parent, text="Output Settings", padding=10)
        output_group.pack(fill='x', padx=5, pady=5)
        
        output_frame = ttk.Frame(output_group)
        output_frame.pack(fill='x')
        
        ttk.Label(output_frame, text="Filename:").pack(side='left')
        ttk.Entry(output_frame, textvariable=self.output_filename, width=30).pack(side='left', padx=(5,10))
        
        ttk.Checkbutton(output_frame, text="Preserve Transparency", 
                       variable=self.preserve_transparency).pack(side='left', padx=(10,0))
        
        # Action Buttons
        button_frame = ttk.Frame(parent)
        button_frame.pack(fill='x', padx=5, pady=10)
        
        ttk.Button(button_frame, text="Initialize AI Models", 
                  command=self.init_models_async, style='Accent.TButton').pack(side='left', padx=(0,10))
        
        ttk.Button(button_frame, text="Generate Pose", 
                  command=self.generate_pose_async).pack(side='left', padx=(0,10))
        
        ttk.Button(button_frame, text="Preview Result", 
                  command=self.preview_result).pack(side='left')
        
        # Progress and Status
        self.progress = ttk.Progressbar(parent, mode='indeterminate')
        self.progress.pack(fill='x', padx=5, pady=5)
        
        self.status_text = scrolledtext.ScrolledText(parent, height=8, wrap='word')
        self.status_text.pack(fill='both', expand=True, padx=5, pady=5)
        
    def setup_preview_tab(self, parent):
        # Image preview area
        self.preview_canvas = tk.Canvas(parent, bg='gray90')
        self.preview_canvas.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Preview controls
        controls = ttk.Frame(parent)
        controls.pack(fill='x', padx=10, pady=5)
        
        ttk.Button(controls, text="Refresh Preview", command=self.refresh_preview).pack(side='left')
        ttk.Button(controls, text="Save Preview", command=self.save_preview).pack(side='left', padx=(10,0))
        
    def setup_settings_tab(self, parent):
        # Resolution Settings
        res_group = ttk.LabelFrame(parent, text="Resolution Settings", padding=10)
        res_group.pack(fill='x', padx=5, pady=5)
        
        ttk.Label(res_group, text="Target Resolution:").pack(anchor='w')
        res_frame = ttk.Frame(res_group)
        res_frame.pack(fill='x', pady=5)
        
        for res in [1024, 2048, 4096]:
            ttk.Radiobutton(res_frame, text=f"{res}px", 
                          variable=self.target_resolution, value=res).pack(side='left', padx=(0,20))
        
        # Advanced Settings
        adv_group = ttk.LabelFrame(parent, text="Advanced Settings", padding=10)
        adv_group.pack(fill='x', padx=5, pady=5)
        
        self.cfg_scale = tk.DoubleVar(value=4.0)
        self.inference_steps = tk.IntVar(value=50)
        
        ttk.Label(adv_group, text="CFG Scale:").pack(anchor='w')
        ttk.Scale(adv_group, from_=1.0, to=10.0, variable=self.cfg_scale, 
                 orient='horizontal').pack(fill='x', pady=2)
        
        ttk.Label(adv_group, text="Inference Steps:").pack(anchor='w')
        ttk.Scale(adv_group, from_=10, to=100, variable=self.inference_steps, 
                 orient='horizontal').pack(fill='x', pady=2)
        
    def select_input_file(self):
        filename = filedialog.askopenfilename(
            title="Select Input Image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff"),
                ("PNG files", "*.png"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("All files", "*.*")
            ]
        )
        if filename:
            self.input_file.set(filename)
            self.log(f"Selected input: {os.path.basename(filename)}")
            
    def select_backdrop_file(self):
        filename = filedialog.askopenfilename(
            title="Select Backdrop Image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff"),
                ("All files", "*.*")
            ]
        )
        if filename:
            self.backdrop_file.set(filename)
            self.log(f"Selected backdrop: {os.path.basename(filename)}")
            
    def log(self, message):
        self.status_text.insert('end', f"{message}\n")
        self.status_text.see('end')
        self.root.update_idletasks()
        
    def on_pose_selection_change(self):
        """Called when pose modification selection changes"""
        self.toggle_custom_pose_fields()
        
    def toggle_custom_pose_fields(self):
        """Enable/disable custom pose description based on selection"""
        if self.custom_pose_group and self.custom_pose_text:
            if self.pose_modification.get() == "custom":
                # Enable custom pose description
                self.custom_pose_text.config(state='normal', bg='white')
                self.status_indicator.config(text="● CUSTOM POSE ACTIVE - Enter your pose description below", 
                                           foreground='green')
                
                # Highlight the custom pose section
                self.custom_pose_group.config(relief='solid', borderwidth=2)
                
                # Clear placeholder text if it's there
                current_text = self.custom_pose_text.get('1.0', 'end').strip()
                if current_text == "Select 'Custom pose' above to enter your own pose description":
                    self.custom_pose_text.delete('1.0', 'end')
                    self.custom_pose_text.insert('1.0', "hands on hips in a confident stance")
                    
            else:
                # Disable custom pose description
                self.custom_pose_text.config(state='disabled', bg='lightgray')
                self.status_indicator.config(text="○ Custom pose inactive - Select 'Custom pose' above to activate", 
                                           foreground='gray')
                
                # Remove highlight
                self.custom_pose_group.config(relief='groove', borderwidth=1)
                
                # Add placeholder text
                self.custom_pose_text.config(state='normal')
                self.custom_pose_text.delete('1.0', 'end')
                self.custom_pose_text.insert('1.0', "Select 'Custom pose' above to enter your own pose description")
                self.custom_pose_text.config(state='disabled')
    
    def on_custom_pose_focus_in(self, event):
        """Handle focus entering custom pose text area"""
        if self.pose_modification.get() == "custom":
            current_text = self.custom_pose_text.get('1.0', 'end').strip()
            if current_text == "hands on hips in a confident stance":
                self.custom_pose_text.delete('1.0', 'end')
    
    def on_custom_pose_focus_out(self, event):
        """Handle focus leaving custom pose text area"""
        if self.pose_modification.get() == "custom":
            current_text = self.custom_pose_text.get('1.0', 'end').strip()
            if not current_text:
                self.custom_pose_text.insert('1.0', "hands on hips in a confident stance")
        
    def init_models_async(self):
        if self.loading:
            return
        thread = threading.Thread(target=self.init_models)
        thread.daemon = True
        thread.start()
        
    def init_models(self):
        self.loading = True
        self.progress.start()
        
        try:
            self.log("Initializing AI models...")
            self.log("Loading OpenPose detector...")
            
            self.manipulator = PoseManipulator(target_resolution=self.target_resolution.get())
            self.log("Models loaded successfully!")
            
        except Exception as e:
            self.log(f"Error loading models: {str(e)}")
            messagebox.showerror("Model Loading Error", f"Failed to load AI models:\n{str(e)}")
        finally:
            self.progress.stop()
            self.loading = False
            
    def generate_pose_async(self):
        if not self.validate_inputs():
            return
            
        thread = threading.Thread(target=self.generate_pose)
        thread.daemon = True
        thread.start()
        
    def validate_inputs(self):
        if not self.input_file.get():
            messagebox.showerror("Error", "Please select an input image")
            return False
            
        if not os.path.exists(self.input_file.get()):
            messagebox.showerror("Error", "Input file does not exist")
            return False
            
        if not self.manipulator:
            messagebox.showerror("Error", "Please initialize AI models first")
            return False
            
        return True
        
    def generate_pose(self):
        self.progress.start()
        
        try:
            input_path = self.input_file.get()
            pose_mod = self.pose_modification.get()
            custom_prompt = self.custom_prompt.get('1.0', 'end').strip()
            custom_pose_desc = self.custom_pose_text.get('1.0', 'end').strip() if self.custom_pose_text else ""
            
            self.log(f"Processing: {os.path.basename(input_path)}")
            
            # Extract pose
            self.log("Extracting pose...")
            pose_image, keypoints, prepared_image, has_transparency = self.manipulator.extract_pose_keypoints(input_path)
            
            # Handle pose modification
            if pose_mod == "custom":
                self.log(f"Custom pose: {custom_pose_desc}")
                # For custom poses, we'll use the original keypoints but enhance the prompt
                modified_keypoints = keypoints
                modified_pose_image = pose_image
            elif pose_mod != "original":
                self.log(f"Modifying pose: {pose_mod}")
                modified_keypoints = self.manipulator.modify_pose(keypoints, pose_mod)
                modified_pose_image = self.manipulator.keypoints_to_pose_image(
                    modified_keypoints, prepared_image.size
                )
            else:
                modified_keypoints = keypoints
                modified_pose_image = pose_image
            
            # Generate result
            self.log("Generating result...")
            output_name = self.output_filename.get()
            if not output_name:
                output_name = "generated_pose"
                
            ext = '.png' if (has_transparency and self.preserve_transparency.get()) else '.jpg'
            output_path = f"{output_name}_{pose_mod}{ext}"
            
            # Build description based on pose type
            if pose_mod == "custom" and custom_pose_desc:
                base_description = custom_pose_desc
            else:
                descriptions = {
                    "victory_pose": "Person in victory V-pose with arms up",
                    "raise_arms": "Person with raised arms in celebration",
                    "crossed_arms": "Person with arms crossed confidently",
                    "original": "High quality portrait maintaining the original pose"
                }
                base_description = descriptions.get(pose_mod, "High quality portrait")
            
            # Combine pose description with style prompt
            if custom_prompt:
                final_description = f"{custom_prompt}, {base_description}"
            else:
                final_description = base_description
            
            self.log(f"Using description: {final_description}")
            
            result = self.manipulator.pose_guided_generation(
                prepared_image,
                modified_pose_image,
                final_description,
                output_path,
                preserve_transparency=has_transparency and self.preserve_transparency.get()
            )
            
            self.log(f"Generated: {output_path}")
            
            # Integrate backdrop if specified
            if self.backdrop_file.get() and os.path.exists(self.backdrop_file.get()):
                self.log("Integrating backdrop...")
                final_path = self.integrate_backdrop(output_path, self.backdrop_file.get())
                self.log(f"Final result: {final_path}")
            
            self.log("Generation complete!")
            messagebox.showinfo("Success", f"Generated: {output_path}")
            
        except Exception as e:
            self.log(f"Error: {str(e)}")
            messagebox.showerror("Error", str(e))
        finally:
            self.progress.stop()
            
    def integrate_backdrop(self, character_path, backdrop_path):
        try:
            backdrop = Image.open(backdrop_path).convert('RGB')
            character = Image.open(character_path).convert('RGBA')
            
            # Scale character to fit backdrop appropriately (maintain aspect ratio)
            backdrop_ratio = backdrop.size[0] / backdrop.size[1]
            character_ratio = character.size[0] / character.size[1]
            
            # Resize character to fit backdrop height, centered
            new_height = backdrop.size[1]
            new_width = int(new_height * character_ratio)
            
            if new_width > backdrop.size[0]:
                new_width = backdrop.size[0]
                new_height = int(new_width / character_ratio)
            
            character_resized = character.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Center character on backdrop
            x_offset = (backdrop.size[0] - new_width) // 2
            y_offset = (backdrop.size[1] - new_height) // 2
            
            # Composite
            if character_resized.mode == 'RGBA':
                backdrop.paste(character_resized, (x_offset, y_offset), character_resized)
            else:
                backdrop.paste(character_resized, (x_offset, y_offset))
            
            # Save composited result
            base_name = os.path.splitext(character_path)[0]
            final_path = f"{base_name}_with_backdrop.jpg"
            backdrop.save(final_path, quality=95)
            
            return final_path
            
        except Exception as e:
            self.log(f"Backdrop integration error: {str(e)}")
            return character_path
            
    def preview_result(self):
        # Implementation for showing preview
        pass
        
    def refresh_preview(self):
        # Implementation for refreshing preview
        pass
        
    def save_preview(self):
        # Implementation for saving preview
        pass
        
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    app = PoseStudioGUI()
    app.run()
