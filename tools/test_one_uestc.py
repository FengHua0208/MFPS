from scipy.io import loadmat
import cv2
import numpy as np
import os.path as osp
import json
from PIL import Image
import pickle
import re
import sys
import os
import math

from sklearn.metrics import average_precision_score
from sklearn.preprocessing import normalize

from iou_utils import get_max_iou, get_good_iou

def compute_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter * 1.0 / union

def set_box_pid(boxes, box, pids, pid):
    for i in range(boxes.shape[0]):
        if np.all(boxes[i] == box):
            pids[i] = pid
            return
    print("Person: %s, box: %s cannot find in images." % (pid, box))

def image_path_at(data_path, image_index, i):
    image_path = osp.join(data_path, image_index[i])
    assert osp.isfile(image_path), "Path does not exist: %s" % image_path
    return image_path

def load_image_index(root_dir, db_name):
    """Load the image indexes for training / testing."""
    # Test images
    test = loadmat(osp.join(root_dir, "annotation", "pool.mat"))
    test = test["pool"].squeeze()
    test = [str(a[0]) for a in test]
    if db_name == "psdb_test":
        return test

    # All images
    all_imgs = loadmat(osp.join(root_dir, "annotation", "Images.mat"))
    all_imgs = all_imgs["Img"].squeeze()
    all_imgs = [str(a[0][0]) for a in all_imgs]

    # Training images = all images - test images
    train = list(set(all_imgs) - set(test))
    train.sort()
    return train

# 用于画框的函数
def draw_boxes(image, boxes, labels, scores, save_path):
    """
    在图像上画框并保存.
    """
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        label = labels[i]
        score = scores[i]
        color = (0, 255, 0)  # 绿色框
        thickness = 2

        # 绘制矩形框
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        # 绘制标签和分数
        text = f"ID: {label}, Score: {score:.2f}"
        cv2.putText(image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness)

    # 保存图片
    cv2.imwrite(save_path, image)

# 修改主函数
if __name__ == "__main__":
    db_name = "psdb_test"
    # 修改为你自己的路径
    root_dir = './data/UESTC-PS/'

    # 指定要测试的行人 ID
    target_pid = "100"  # 假设要测试的行人 ID 是 1001

    with open(root_dir + '/annotations/test.json', 'r') as fid:
        test_det = json.load(fid)
    id_to_img = dict()
    img_to_id = dict()
    for td in test_det['images']:
        im_name = os.path.join(td['file_name'].split('/')[0], td['file_name'].split('/')[-1])
        im_id = td['id']
        id_to_img[im_id] = im_name
        img_to_id[im_name] = im_id

    # 修改为你自己的工作目录
    results_path = sys.argv[1]
    with open(results_path, 'rb') as fid:
        all_dets = pickle.load(fid)

    gallery_dicts = {}
    for i, dets in enumerate(all_dets):
        image_id = i
        gallery_dicts[image_id] = dict()
        gallery_dicts[image_id]['bbox'] = dets[0][:, :4]
        gallery_dicts[image_id]['scores'] = dets[0][:, 4]
        gallery_dicts[image_id]['feats'] = dets[0][:, 5:]

    # 设置阈值
    all_thresh = [0.25]
    for thresh in all_thresh:
        if db_name == "psdb_test":
            gallery_size = 100
            test = loadmat(osp.join(root_dir, "query_gallery.mat"))
            query = test['test'][0]['query'][0][0]
            gallery = test['test'][0]['gallery'][0][0]

            for query_item, gallery_items in zip(query, gallery):
                # 获取 query 中的行人 ID
                pid = query_item[0][0]['pid'][0]  # 读取行人 ID
                if str(pid) != target_pid:
                    continue  # 如果不是指定的行人 ID，跳过

                # 处理 query
                seg = query_item[0][0]['imname'][0].split('/')[0]
                im_name = query_item[0][0]['imname'][0].split('/')[-1]
                query_gt_box = query_item[0, 0][1].squeeze().astype(np.int32)
                query_gt_box[2:] += query_gt_box[:2]
                query_dict = gallery_dicts[img_to_id[os.path.join(seg, im_name)]]
                query_boxes = query_dict['bbox']

                if query_boxes.shape[0] > 0:
                    iou, iou_max, nmax = get_max_iou(query_boxes, query_gt_box)
                else:
                    continue

                query_feat = query_dict['feats'][nmax]
                query_feat = normalize(query_feat[np.newaxis, :], axis=1).ravel()

                # 处理 gallery
                for gallery_item in gallery_items[0]:
                    seg = gallery_item[0][0]['imname'][0].split('/')[0]
                    im_name = gallery_item[0][0]['imname'][0].split('/')[-1]
                    gallery_imname = os.path.join(seg, im_name)

                    gt = gallery_item[0, 0][1].squeeze().astype(np.int32)
                    img_id = img_to_id[gallery_imname]

                    # 筛选检测结果
                    det = np.asarray(gallery_dicts[img_id]['bbox'])
                    scores = np.asarray(gallery_dicts[img_id]['scores'])
                    keep_inds = np.where(scores >= thresh)
                    scores = scores[keep_inds]
                    det = det[keep_inds]
                    gallery_feat = gallery_dicts[img_id]['feats'][keep_inds]

                    if gallery_feat.shape[0] > 0:
                        gallery_feat = normalize(gallery_feat, axis=1)
                    else:
                        continue

                    sim = gallery_feat.dot(query_feat).ravel()
                    label = np.zeros(len(sim), dtype=np.int32)

                    if gt.size > 0:
                        gt_w, gt_h = gt[2], gt[3]
                        gt[2:] += gt[:2]
                        iou_thresh = min(0.5, (gt_w * gt_h * 1.0) / ((gt_w + 10) * (gt_h + 10)))
                        inds = np.argsort(sim)[::-1]
                        sim = sim[inds]
                        det = det[inds]
                        for j, roi in enumerate(det[:, :4]):
                            if compute_iou(roi, gt) >= iou_thresh:
                                label[j] = 1
                                break

                    # 画框并保存
                    img_path = image_path_at(root_dir, id_to_img, img_id)
                    image = cv2.imread(img_path)
                    save_path = osp.join('./output', f"{im_name}_result.jpg")  # 输出路径
                    draw_boxes(image, det, label, scores, save_path)
                    print(f"Saved result image: {save_path}")
