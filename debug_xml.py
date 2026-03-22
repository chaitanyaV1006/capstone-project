import os
import xml.etree.ElementTree as ET

# CONFIG
JAAD_PATH = "JAAD/annotations"

# Get the first XML file found
files = [f for f in os.listdir(JAAD_PATH) if f.endswith('.xml')]
if not files:
    print("No XML files found!")
    exit()

filename = files[0] # Pick the first one
print(f"Inspecting file: {filename}...")

tree = ET.parse(os.path.join(JAAD_PATH, filename))
root = tree.getroot()

found_ped = False
for track in root.findall('track'):
    # Print the Track's main attributes (e.g., label, id, etc.)
    print(f"\n--- Found Track: {track.attrib} ---")
    
    if track.attrib.get('label') == 'pedestrian':
        found_ped = True
        
        # Now look inside the boxes for behavior tags
        boxes = track.findall('box')
        if boxes:
            first_box = boxes[0]
            print(f"  > Box Attributes: {first_box.attrib}")
            
            # Look for HIDDEN attributes inside the box
            attributes = first_box.findall('attribute')
            if attributes:
                print("  > Behavior Tags found:")
                for att in attributes:
                    print(f"    - Name: '{att.attrib.get('name')}' | Value: '{att.text}'")
            else:
                print("  > No behavior tags inside this box.")
        
        # Stop after 2 pedestrians so we don't flood the screen
        break 

if not found_ped:
    print("No pedestrians found in this file.")