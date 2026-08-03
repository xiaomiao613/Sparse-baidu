import cv2
import numpy as np
from mmdet.datasets.builder import PIPELINES

@PIPELINES.register_module()
class UndistortImage(object):
    def __init__(self):
        pass

    def __call__(self, results):
        imgs = results["img"]
        N = len(imgs)
        new_imgs = []

        for i in range(N):
            img_data = imgs[i]
            cam_intrinsic_data = results["cam_intrinsic"][i]

            K = np.array(cam_intrinsic_data['K'], dtype=np.float32)  # 相机内参
            D = np.array(cam_intrinsic_data['D'], dtype=np.float32)  # 畸变参数

            # 保持相机内参不变
            newK = K.copy()

            # 去畸变
            undistorted = cv2.undistort(img_data, K, D, None, newK)

            new_imgs.append(undistorted)

        # 替换原图
        results["img"] = new_imgs  
        return results

    def __repr__(self):
        return self.__class__.__name__


