import os
import shutil
from pathlib import Path

def convert_dsifn_to_levir(src_dir, dest_dir):
    """
    Converts the DSIFN dataset format to the LEVIR-CD dataset format.
    
    DSIFN structure:
    train/
      A/, B/, label/
    test/
      A/, B/, label/
      
    LEVIR-CD structure:
    A/, B/, label/, list/ (train.txt, test.txt, val.txt)
    """
    src_path = Path(src_dir)
    dest_path = Path(dest_dir)

    # 1. Create LEVIR format directories
    dirs_to_create = ['A', 'B', 'label', 'list']
    for d in dirs_to_create:
        (dest_path / d).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {dest_path / d}")

    # 2. Process 'train' and 'test' splits
    splits = ['train', 'test']

    for split in splits:
        split_src = src_path / split
        
        # We will collect the filenames for the list text file
        file_list = []
        
        a_folder = split_src / 'A'
        b_folder = split_src / 'B'
        label_folder = split_src / 'label'

        if not a_folder.exists():
            print(f"Warning: {a_folder} does not exist, skipping {split}")
            continue

        print(f"Processing '{split}' split...")
        
        for img_path in a_folder.glob('*.png'):
            img_name = img_path.name
            
            b_img_path = b_folder / img_name
            label_img_path = label_folder / img_name

            # Copy to destination A
            shutil.copy(str(img_path), str(dest_path / 'A' / img_name))
            
            # Copy to destination B
            if b_img_path.exists():
                shutil.copy(str(b_img_path), str(dest_path / 'B' / img_name))
            else:
                print(f"Warning: {b_img_path} not found.")
            
            # Copy to destination label
            if label_img_path.exists():
                shutil.copy(str(label_img_path), str(dest_path / 'label' / img_name))
            else:
                print(f"Warning: {label_img_path} not found.")
            
            # Add to list
            # Note: Some models expect the extension (.png) in the list, others expect just the stem.
            # We are writing the full filename (e.g. 0_1.png). 
            # If your dataloader needs it without extension, change `img_name` to `img_path.stem` below.
            file_list.append(img_name)
        
        # Write to list file (train.txt, test.txt)
        list_file = dest_path / 'list' / f'{split}.txt'
        with open(list_file, 'w') as f:
            for item in file_list:
                f.write(f"{item}\n")
        
        print(f"-> Processed {len(file_list)} images for '{split}' split. List saved to {list_file.name}")

    # 3. Create an empty val.txt (since DSIFN only has train/test by default)
    # If you want to use part of train as val, you can manually split train.txt later.
    val_file = dest_path / 'list' / 'val.txt'
    if not val_file.exists():
        with open(val_file, 'w') as f:
            pass
        print(f"Created empty list file: {val_file.name}")

    print("\nConversion complete!")
    print(f"New dataset is available at: {dest_path}")

if __name__ == '__main__':
    # Define source and destination paths
    src = r"C:\Users\srush\OneDrive\Documents\Honors\Datasets\DSIFN Train Test"
    dest = r"C:\Users\srush\OneDrive\Documents\Honors\Datasets\DSIFN-CD256"
    
    convert_dsifn_to_levir(src, dest)
