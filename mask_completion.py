import cv2
import numpy as np
import os
import shutil
import torch
from argparse import ArgumentParser
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor, build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

def pad_image(image):
    h, w = image.shape[:2]
    if h > w:
        padding = (h - w, 0)
        padded_image = cv2.copyMakeBorder(image, 0, 0, padding[0], 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    else:
        padding = (w - h, 0)
        padded_image = cv2.copyMakeBorder(image, padding[0], 0, 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return padded_image

def save_mask(out_mask, out_base_path, frame_name):
    out_mask_binary = out_mask * 1
    if np.max(out_mask_binary) == 1:
        out_mask = (out_mask_binary * 255).squeeze(0).astype(np.uint8)
    else:
        out_mask = out_mask_binary.squeeze(0).astype(np.uint8)
    print(out_mask.shape)
    Image.fromarray(out_mask).save(os.path.join(out_base_path, frame_name + ".png"))
    #cv2.imwrite(str(out_frame_idx) + ".png", out_mask)

def convert_png_to_jpg(directory):
    """
    Converts all PNG files in a directory to JPG format.
    The converted files are saved in the same directory.
    
    :param directory: Path to the directory containing PNG files.
    """
    for file_name in os.listdir(directory):
        if file_name.lower().endswith('.png'):
            png_path = os.path.join(directory, file_name)
            jpg_path = os.path.join(directory, os.path.splitext(file_name)[0] + '.jpg')
            
            # Open the PNG file
            with Image.open(png_path) as img:
                # Convert to RGB mode and save as JPG
                rgb_img = img.convert('RGB')
                rgb_img.save(jpg_path, 'JPEG')
            
            print(f"Converted {file_name} to {os.path.basename(jpg_path)}")

def search_for_mask(mask_folder, frame_name):
    masks = os.listdir(mask_folder)
    mask_filenames = [os.path.splitext(os.path.basename(f))[0] for f in masks]
    if frame_name in mask_filenames:
        print("Found")
        return True
    else:
        print("Not Found")
        return False

def complete_mask(predictor, mask, video_dir, out_base_path, frame_name):
    if not os.path.exists(out_base_path):
        os.makedirs(out_base_path)
    convert_png_to_jpg(video_dir)
    frame_names = [
        p for p in os.listdir(video_dir)
        if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG"]
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(video_dir)

        # add new prompts and instantly get the output on the same frame
        mask = cv2.imread(mask, cv2.IMREAD_GRAYSCALE)
        #padded_mask = pad_image(mask)
        frame_idx, object_ids, masks = predictor.add_new_mask(state, 0, 0, mask)

        # propagate the prompts to get masklets throughout the video
        video_segments = {}
        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(state):
            video_segments[out_frame_idx] = {
                out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                for i, out_obj_id in enumerate(out_obj_ids)
            }
        
        out_mask = video_segments[1][0]
        print(out_mask)
        save_mask(out_mask, out_base_path, frame_name)

def closest_point_to_center(mask):
    #import pdb; pdb.set_trace()
    non_zero_points = np.argwhere(mask > 0)
    center_y, center_x = np.mean(non_zero_points, axis=0).astype(int)
    distances = np.linalg.norm(non_zero_points - [center_y, center_x], axis=1)
    closest_point_idx = np.argmin(distances)
    closest_point = non_zero_points[closest_point_idx]
    
    return np.array([[closest_point[1], closest_point[0]]])

def main():
    parser = ArgumentParser()
    parser.add_argument('--videos', default=None)
    parser.add_argument('--benchmark-dir', default=None)
    parser.add_argument('--masks-left', default=None)
    parser.add_argument('--masks-right', default=None)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    vals = vars(args)
    
    if vals['videos'] and vals['masks_left'] and vals['masks_right'] and vals['out']:
        checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
        model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
        predictor = build_sam2_video_predictor(model_cfg, checkpoint)  
        video_path = vals['videos']
        masks_left_path = vals['masks_left']
        masks_right_path = vals['masks_right']
        out = vals['out']
        videos = os.listdir(video_path)
        for video in videos:
            if search_for_mask(masks_left_path, video):
                mask = os.path.join(masks_left_path, video + ".png")
                video_dir = os.path.join(video_path, video)
                out_base_path = os.path.join(out, 'left')
                complete_mask(predictor, mask, video_dir, out_base_path, video)
            if search_for_mask(masks_right_path, video):
                mask = os.path.join(masks_right_path, video + ".png")
                video_dir = os.path.join(video_path, video)
                out_base_path = os.path.join(out, 'right')
                complete_mask(predictor, mask, video_dir, out_base_path, video)
    elif vals['benchmark_dir']:
        checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
        model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
        sam2_model = build_sam2(model_cfg, checkpoint, device="cuda" if torch.cuda.is_available() else "cpu")
        predictor = SAM2ImagePredictor(sam2_model)  
        benchmark_path = vals['benchmark_dir']
        video_folders = os.listdir(benchmark_path)
        for video_folder in video_folders:
            video_folder_path = os.path.join(benchmark_path, video_folder)
            videos = os.listdir(video_folder_path)
            for video in videos:
                video_dir = os.path.join(video_folder_path, video)
                files = os.listdir(video_dir)
                if ('aff_left.png' in files or 'aff_right.png' in files) and 'inpainting.png' in files:
                    """
                    intermediate_dir = os.path.join(video_dir, 'video')
                    if not os.path.exists(intermediate_dir):
                        os.makedirs(intermediate_dir)
                    shutil.copy(os.path.join(video_dir, 'inpainting.png'), os.path.join(intermediate_dir, '1.png'))
                    shutil.copy(os.path.join(video_dir, 'inpainting.png'), os.path.join(intermediate_dir, '2.png'))
                    """
                    #import pdb; pdb.set_trace()
                    aff_left_path = os.path.join(video_dir, 'aff_left.png')
                    aff_right_path = os.path.join(video_dir, 'aff_right.png')
                    img = cv2.imread(os.path.join(video_dir, 'inpainting.png'))
                    if os.path.exists(aff_left_path):
                        aff_left = cv2.imread(aff_left_path, cv2.IMREAD_GRAYSCALE)
                        query_point = closest_point_to_center(aff_left)
                        label = np.array([1])
                        img = cv2.resize(img, aff_left.shape)
                        predictor.set_image(img)
                        mask, _, _ = predictor.predict(
                            point_coords=query_point,
                            point_labels=label,
                            multimask_output=False
                        )
                        cv2.imwrite(os.path.join(video_dir, 'obj_left.png'), (mask[0]*255).astype(int))
                    if os.path.exists(aff_right_path):
                        aff_right = cv2.imread(aff_right_path, cv2.IMREAD_GRAYSCALE)
                        query_point = closest_point_to_center(aff_right)
                        label = np.array([1])
                        img = cv2.resize(img, aff_right.shape)
                        predictor.set_image(img)
                        mask, _, _ = predictor.predict(
                            point_coords=query_point,
                            point_labels=label,
                            multimask_output=False
                        )
                        cv2.imwrite(os.path.join(video_dir, 'obj_right.png'), (mask[0]*255).astype(int))
                    #shutil.rmtree(intermediate_dir)
                    



    
if __name__ == '__main__':
    main()

