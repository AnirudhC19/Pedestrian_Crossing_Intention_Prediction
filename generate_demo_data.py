"""
Generates a lightweight mock JAAD dataset in ./JAAD to allow testing
and running dataset loading and model training without downloading 100GB of video files.
"""

import os
import cv2
import numpy as np

def create_demo_jaad_dataset(base_dir='./JAAD'):
    print(f"Creating mock JAAD dataset structure in: {os.path.abspath(base_dir)}")
    
    # 1. Directory structure
    dirs = [
        os.path.join(base_dir, 'split_ids', 'default'),
        os.path.join(base_dir, 'annotations'),
        os.path.join(base_dir, 'annotations_vehicle'),
        os.path.join(base_dir, 'annotations_traffic'),
        os.path.join(base_dir, 'annotations_attributes'),
        os.path.join(base_dir, 'annotations_appearance'),
        os.path.join(base_dir, 'JAAD_clips'),
        os.path.join(base_dir, 'images', 'video_0001'),
        os.path.join(base_dir, 'data_cache')
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

    # 2. Split IDs
    video_id = 'video_0001'
    for split in ['train', 'val', 'test']:
        split_file = os.path.join(base_dir, 'split_ids', 'default', f'{split}.txt')
        with open(split_file, 'w', encoding='utf-8') as f:
            f.write(f"{video_id}\n")
        print(f"  [+] Created {split_file}")

    # 3. Create mock annotation XML
    # Matches the CVAT / JAAD annotation format with 60 frames and pedestrian track
    annotation_xml = '''<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <meta>
    <task>
      <id>1</id>
      <name>video_0001</name>
      <size>60</size>
      <mode>interpolation</mode>
      <start_frame>0</start_frame>
      <stop_frame>59</stop_frame>
      <frame_filter></frame_filter>
    </task>
  </meta>
  <track id="0" label="pedestrian">
'''
    # Add 60 frames of bounding boxes moving across the street
    for frame in range(60):
        xtl = 400 + frame * 3
        ytl = 300
        xbr = xtl + 60
        ybr = ytl + 150
        action = 1 if frame >= 20 else 0
        annotation_xml += f'''    <box frame="{frame}" xtl="{xtl}.0" ytl="{ytl}.0" xbr="{xbr}.0" ybr="{ybr}.0" outside="0" occluded="0">
      <attribute name="action">{action}</attribute>
      <attribute name="cross">1</attribute>
      <attribute name="look">1</attribute>
    </box>
'''
    annotation_xml += '''  </track>
</annotations>
'''
    xml_path = os.path.join(base_dir, 'annotations', 'video_0001.xml')
    with open(xml_path, 'w', encoding='utf-8') as f:
        f.write(annotation_xml)
    print(f"  [+] Created {xml_path}")

    # 4. Generate mock image frames
    img_dir = os.path.join(base_dir, 'images', 'video_0001')
    # Generate 60 minimal frames with synthetic street scene
    print("  [+] Generating 60 synthetic video frames in ./JAAD/images/video_0001...")
    for frame in range(60):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        # Sky
        img[0:200, :] = [180, 140, 100]
        # Road
        img[200:480, :] = [50, 50, 50]
        # Sidewalk
        img[200:260, :] = [120, 120, 120]
        # Draw pedestrian box
        xtl = 400 + frame * 3
        ytl = 300
        xbr = xtl + 60
        ybr = ytl + 150
        cv2.rectangle(img, (xtl, ytl), (xbr, ybr), (0, 0, 255), 2)
        cv2.putText(img, f"Frame {frame:05d}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        frame_name = f"{frame:05d}.png"
        cv2.imwrite(os.path.join(img_dir, frame_name), img)

    print("Demo JAAD dataset created successfully!")

if __name__ == '__main__':
    create_demo_jaad_dataset()
