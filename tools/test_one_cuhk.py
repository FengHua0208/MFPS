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

if __name__ == "__main__":
    db_name = "psdb_test"
    # change to your own path
    root_dir = './data/cuhk/'

    with open(root_dir + '/annotation/test_new.json', 'r') as fid:
        test_det = json.load(fid)
    id_to_img = dict()
    img_to_id = dict()
    for td in test_det['images']:
        im_name = td['file_name'].split('/')[-1]
        im_id = td['id']
        id_to_img[im_id] = im_name
        img_to_id[im_name] = im_id

    # change to your own working dirs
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


    all_thresh = [0.25]
    #iou_thresh = 0.6
    #all_thresh = [0.05, 0.1, 0.15, 0.18, 0.2, 0.22, 0.25]
    #all_thresh = [0.15 + 0.01 * i for i in range(11)]
    for thresh in all_thresh:
        if db_name == "psdb_test":
            gallery_size= 100
            test = loadmat(osp.join(root_dir, "annotation/test/train_test/TestG{:d}.mat".format(gallery_size)))
            test = test["TestG{:d}".format(gallery_size)].squeeze()

            aps = []
            accs = []
            topk = [1, 5, 10]
            # 假设你在处理查询时已经找到了要查看的查询
            for index, item in enumerate(test):
                # 只处理第一个查询
                if index == 0:  # 替换为你想查看的查询索引
                    im_name = str(item["Query"][0, 0][0][0])
                    query_gt_box = item["Query"][0, 0][1].squeeze().astype(np.int32)
                    query_gt_box[2:] += query_gt_box[:2]

                    query_dict = gallery_dicts[img_to_id[im_name]]
                    query_boxes = query_dict['bbox']

                    if (query_boxes.shape[0] > 0 and query_gt_box.shape[0] > 0):
                        # print('a',query_boxes)
                        # print('b',query_gt_box)
                        iou, iou_max, nmax = get_max_iou(query_boxes, query_gt_box)
                    else:
                        continue

                    query_feat = query_dict['feats'][nmax]
                    query_feat = normalize(query_feat[np.newaxis, :], axis=1).ravel()

                    # 遍历图库图像
                    gallery = item["Gallery"].squeeze()
                    for im_name, box, _ in gallery:
                        gallery_imname = str(im_name[0])
                        gt = box[0].astype(np.int32)

                        # 获取匹配图像的ID和检测框
                        img_id = img_to_id[gallery_imname]
                        det = np.asarray(gallery_dicts[img_id]['bbox'])
                        scores = np.asarray(gallery_dicts[img_id]['scores'])
                        keep_inds = np.where(scores >= thresh)
                        det = det[keep_inds]
                        all_imgs = loadmat(osp.join(root_dir, "annotation", "Images.mat"))
                        all_imgs = all_imgs["Img"].squeeze()
                        all_imgs = [str(a[0][0]) for a in all_imgs]
                        # 可视化匹配的图像
                        image_path = image_path_at(root_dir, all_imgs, img_id)  # 获取图像路径
                        image = cv2.imread(image_path)

                        # 绘制匹配框
                        for roi in det:
                            x1, y1, x2, y2 = map(int, roi)
                            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        # 绘制查询框
                        x1, y1, x2, y2 = map(int, query_gt_box)
                        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)  # 蓝色框为查询框

                        # 显示图像
                        cv2.imshow('Matching Image', image)
                        cv2.waitKey(0)  # 等待按键
                        cv2.destroyAllWindows()

                        # 保存图像
                        save_path = osp.join('output', f'matched_{index}_{gallery_imname}.png')  # 输出路径
                        cv2.imwrite(save_path, image)



