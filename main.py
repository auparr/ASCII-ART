import cv2
import os
import sys
import time
import numpy as np
from multiprocessing import Pool, cpu_count
import threading
from queue import Queue

class ASCIIVideoPlayer:
    """
    High-performance ASCII video player with advanced optimizations
    """
    
    # Multiple character sets for different quality levels
    CHAR_SETS = {
        'simple': " .:-=+*#%@",
        'standard': " .'`^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
        'detailed': " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
        'blocks': " ░▒▓█",
        'fine': " .·:;!=*#$@"
    }
    
    def __init__(self, video_path, width=120, char_set='standard', 
                 enhance_contrast=True, sharpen=True, gamma=0.8,
                 use_multiprocessing=False, buffer_size=30):
        """
        Initialize the ASCII video player with advanced options
        
        Args:
            video_path: Path to video file
            width: Character width of output
            char_set: Character set to use ('simple', 'standard', 'detailed', 'blocks', 'fine')
            enhance_contrast: Enable CLAHE contrast enhancement
            sharpen: Enable sharpening filter
            gamma: Gamma correction value (0.5-1.5, lower = brighter)
            use_multiprocessing: Enable parallel processing (for high-res videos)
            buffer_size: Number of frames to buffer ahead
        """
        self.video_path = video_path
        self.width = width
        self.ascii_chars = self.CHAR_SETS.get(char_set, self.CHAR_SETS['standard'])
        self.enhance_contrast = enhance_contrast
        self.sharpen = sharpen
        self.gamma = gamma
        self.use_multiprocessing = use_multiprocessing
        self.buffer_size = buffer_size
        
        # Video properties
        self.cap = None
        self.fps = 0
        self.total_frames = 0
        self.frame_width = 0
        self.frame_height = 0
        
        # Performance tracking
        self.frame_times = []
        
        # Initialize CLAHE once for performance
        if self.enhance_contrast:
            self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        
        # Sharpening kernel
        if self.sharpen:
            self.sharpen_kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ], dtype=np.float32)
    
    def open_video(self):
        """Open video file and extract properties"""
        if not os.path.exists(self.video_path):
            raise FileNotFoundError(f"Video file '{self.video_path}' not found.")
        
        self.cap = cv2.VideoCapture(self.video_path)
        
        if not self.cap.isOpened():
            raise IOError(f"Cannot open video file '{self.video_path}'.")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        return True
    
    def process_frame(self, frame):
        """
        Process a single frame with all enhancements
        Optimized for maximum performance and quality
        """
        # Calculate height maintaining aspect ratio
        height = int(frame.shape[0] * self.width / frame.shape[1] / 2.2)
        height = max(1, height)
        
        # High-quality resize
        resized = cv2.resize(frame, (self.width, height), interpolation=cv2.INTER_AREA)
        
        # Convert to grayscale efficiently
        if len(resized.shape) == 3:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        else:
            gray = resized
        
        # Apply enhancements
        processed = gray
        
        if self.enhance_contrast:
            processed = self.clahe.apply(processed)
        
        if self.sharpen:
            processed = cv2.filter2D(processed, -1, self.sharpen_kernel)
            processed = np.clip(processed, 0, 255).astype(np.uint8)
        
        # Normalize and apply gamma correction
        normalized = processed.astype(np.float32) / 255.0
        
        if self.gamma != 1.0:
            normalized = np.power(normalized, self.gamma)
        
        # Vectorized ASCII conversion (much faster than loops)
        indices = (normalized * (len(self.ascii_chars) - 1)).astype(np.int32)
        
        # Convert to ASCII using numpy array indexing
        char_array = np.array(list(self.ascii_chars))
        ascii_array = char_array[indices]
        
        # Join rows efficiently
        ascii_lines = [''.join(row) for row in ascii_array]
        
        return '\n'.join(ascii_lines)
    
    def process_frame_wrapper(self, frame):
        """Wrapper for multiprocessing"""
        return self.process_frame(frame)
    
    def buffered_playback(self):
        """
        Play video with frame buffering for smooth playback
        """
        frame_delay = 1.0 / self.fps
        frame_buffer = Queue(maxsize=self.buffer_size)
        stop_buffering = threading.Event()
        
        def buffer_frames():
            """Background thread to buffer frames"""
            while not stop_buffering.is_set():
                if frame_buffer.qsize() < self.buffer_size:
                    ret, frame = self.cap.read()
                    if not ret:
                        frame_buffer.put(None)  # Signal end of video
                        break
                    try:
                        ascii_art = self.process_frame(frame)
                        frame_buffer.put(ascii_art)
                    except Exception as e:
                        print(f"Error processing frame: {e}")
                        break
                else:
                    time.sleep(0.001)  # Avoid busy waiting
        
        # Start buffering thread
        buffer_thread = threading.Thread(target=buffer_frames, daemon=True)
        buffer_thread.start()
        
        # Wait for initial buffer
        time.sleep(0.5)
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                frame_start = time.time()
                
                # Get frame from buffer
                ascii_art = frame_buffer.get(timeout=5)
                
                if ascii_art is None:  # End of video
                    break
                
                # Clear screen and display
                os.system('cls' if os.name == 'nt' else 'clear')
                print(ascii_art, end='')
                
                # Progress info
                frame_count += 1
                elapsed = time.time() - start_time
                actual_fps = frame_count / elapsed if elapsed > 0 else 0
                
                sys.stdout.write(f"\n\n[Frame {frame_count}/{self.total_frames}] "
                                f"[{elapsed:.1f}s] [FPS: {actual_fps:.1f}] "
                                f"[Buffer: {frame_buffer.qsize()}]")
                sys.stdout.flush()
                
                # Maintain frame rate
                processing_time = time.time() - frame_start
                sleep_time = max(0, frame_delay - processing_time)
                time.sleep(sleep_time)
                
                # Track performance
                self.frame_times.append(processing_time)
                
        except KeyboardInterrupt:
            print("\n\nPlayback interrupted by user.")
        except Exception as e:
            print(f"\n\nError during playback: {e}")
        finally:
            stop_buffering.set()
            buffer_thread.join(timeout=1)
    
    def simple_playback(self):
        """
        Simple playback without buffering (lower memory usage)
        """
        frame_delay = 1.0 / self.fps
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                frame_start = time.time()
                
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Process and display
                ascii_art = self.process_frame(frame)
                
                os.system('cls' if os.name == 'nt' else 'clear')
                print(ascii_art, end='')
                
                # Progress info
                frame_count += 1
                elapsed = time.time() - start_time
                actual_fps = frame_count / elapsed if elapsed > 0 else 0
                
                sys.stdout.write(f"\n\n[Frame {frame_count}/{self.total_frames}] "
                                f"[{elapsed:.1f}s] [FPS: {actual_fps:.1f}]")
                sys.stdout.flush()
                
                # Maintain frame rate
                processing_time = time.time() - frame_start
                sleep_time = max(0, frame_delay - processing_time)
                time.sleep(sleep_time)
                
                self.frame_times.append(processing_time)
                
        except KeyboardInterrupt:
            print("\n\nPlayback interrupted by user.")
        except Exception as e:
            print(f"\n\nError during playback: {e}")
    
    def play(self, use_buffering=True):
        """
        Main playback method
        """
        self.open_video()
        
        # Display video information
        print("=" * 70)
        print(f"{'ASCII VIDEO PLAYER - ULTIMATE EDITION':^70}")
        print("=" * 70)
        print(f"\nVideo: {os.path.basename(self.video_path)}")
        print(f"Resolution: {self.frame_width}x{self.frame_height}")
        print(f"FPS: {self.fps:.2f}")
        print(f"Total Frames: {self.total_frames}")
        print(f"Duration: {self.total_frames / self.fps:.2f}s")
        print(f"ASCII Width: {self.width} characters")
        print(f"Character Set: {len(self.ascii_chars)} levels")
        print(f"Enhancements: Contrast={self.enhance_contrast}, "
              f"Sharpen={self.sharpen}, Gamma={self.gamma}")
        print(f"Buffering: {'Enabled' if use_buffering else 'Disabled'}")
        print("\nPress Ctrl+C to stop playback")
        print("=" * 70)
        
        time.sleep(2)
        
        # Choose playback method
        try:
            if use_buffering:
                self.buffered_playback()
            else:
                self.simple_playback()
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources and show statistics"""
        if self.cap:
            self.cap.release()
        
        if self.frame_times:
            avg_time = np.mean(self.frame_times)
            max_time = np.max(self.frame_times)
            min_time = np.min(self.frame_times)
            
            print("\n\n" + "=" * 70)
            print("PERFORMANCE STATISTICS")
            print("=" * 70)
            print(f"Average frame processing time: {avg_time*1000:.2f}ms")
            print(f"Min/Max processing time: {min_time*1000:.2f}ms / {max_time*1000:.2f}ms")
            print(f"Theoretical max FPS: {1/avg_time:.2f}")
            print("=" * 70)


def main():
    """Interactive main function with advanced options"""
    print("=" * 70)
    print(f"{'ASCII VIDEO PLAYER - ULTIMATE EDITION':^70}")
    print("=" * 70)
    print("\nMaximum quality ASCII video conversion with advanced optimizations")
    print()
    
    # Get video path
    video_path = input("Enter video path: ").strip().strip('"').strip("'")
    
    # Get width
    try:
        width_input = input("Enter width (40-500, default 120): ").strip()
        width = int(width_input) if width_input else 120
        width = max(40, min(width, 500))
    except ValueError:
        width = 120
    
    # Get character set
    print("\nCharacter sets:")
    print("  1. Simple (10 chars) - Fast, low detail")
    print("  2. Standard (70 chars) - Balanced (default)")
    print("  3. Detailed (75 chars) - Maximum detail")
    print("  4. Blocks (4 chars) - Stylized, high contrast")
    print("  5. Fine (10 chars) - Smooth gradients")
    
    char_choice = input("Choose character set (1-5, default 2): ").strip()
    char_sets = ['simple', 'standard', 'detailed', 'blocks', 'fine']
    if char_choice and char_choice in '12345':
        char_set = char_sets[int(char_choice) - 1]
    else:
        char_set = 'standard'
    
    # Enhancement options
    enhance = input("Enable contrast enhancement? (Y/n): ").strip().lower() != 'n'
    sharpen = input("Enable sharpening? (Y/n): ").strip().lower() != 'n'
    
    try:
        gamma_input = input("Gamma correction (0.5-1.5, default 0.8): ").strip()
        gamma = float(gamma_input) if gamma_input else 0.8
        gamma = max(0.5, min(gamma, 1.5))
    except ValueError:
        gamma = 0.8
    
    # Buffering
    use_buffering = input("Enable frame buffering for smooth playback? (Y/n): ").strip().lower() != 'n'
    
    # Create player and play
    player = ASCIIVideoPlayer(
        video_path=video_path,
        width=width,
        char_set=char_set,
        enhance_contrast=enhance,
        sharpen=sharpen,
        gamma=gamma,
        use_multiprocessing=False,
        buffer_size=30
    )
    
    player.play(use_buffering=use_buffering)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nExiting...")
    except Exception as e:
        print(f"\n\nFatal error: {e}")
        import traceback
        traceback.print_exc()