#include "system.h"
#include <opencv4/opencv2/opencv.hpp>
#include <opencv4/opencv2/imgproc/types_c.h>
#include <opencv4/opencv2/highgui.hpp>
#include "system_opt.h"
#include "face_detect.h"
#include "face_landmark98.h"
#include "smoke_detect.h"
#include "phonecall_detect.h"

#include "facialMovement.h"
using namespace cv;

#define SMOKE_FLAG 0
#define PHONE_FLAG 1
#define TIRE_FLAG  2
// 寻找第三方疲劳检测开源模型，和训练源码，带QT
typedef struct{
    // ================== smoke_detect ==================
    smoke_detect_result_group_t smoke_result;
    // ================ phonecall_detect ================
    phonecall_detect_result_group_t phonecall_result;
    // =================== landmask98 ===================
	int face_number;
    // face_detect
	std::vector<det> face_result;
    // landmask98
    float ratio; //缩放比例
    std::vector<KeyPointType> keyPoints;
    
    // ======== [output] ========
    int drvState;
}Result_t;

Mat algorithm_image;
pthread_mutex_t img_lock;
// 识别线程
void *detect_thread_entry(void *para)
{
	int ret;
	Result_t *pResult = (Result_t *)para;//???????????????

    // 吸烟模型初始化
	rknn_context smokeCtx;
	smoke_detect_init(&smokeCtx, "/userdata/DMS/EASY-EAI-Toolkit-C-Solution/solu-dms-usb_camera/model/smoke_detect.model");
    
    // 打电话模型初始化
	rknn_context pcCtx;
	phonecall_detect_init(&pcCtx, "/userdata/DMS/EASY-EAI-Toolkit-C-Solution/solu-dms-usb_camera/model/phonecall_detect.model");
    
	// 疲劳驾驶相关参数、模型初始化
	int tired_count = 0;
	rknn_context faceCtx, landmarkCtx;
	face_detect_init(&faceCtx, "/userdata/DMS/EASY-EAI-Toolkit-C-Solution/solu-dms-usb_camera/model/face_detect.model");
	face_landmark98_init(&landmarkCtx, "/userdata/DMS/EASY-EAI-Toolkit-C-Solution/solu-dms-usb_camera/model/face_landmark98.model");
	
	Mat image;
	while(1)
	{
		// printf("开始进入模型检测循环 !!\n");
        if(algorithm_image.empty()) {
			printf("algorithm_image.empty !!\n");
			usleep(5);
            continue;
        } 
		// printf("pthread_mutex_lock 开始 !!\n");
		pthread_mutex_lock(&img_lock);
		image = algorithm_image.clone();//线程锁的问题，主程序锁住线程，以至于本行一直等待主程序解锁
		pthread_mutex_unlock(&img_lock);
		// printf("pthread_mutex_unlock 结束 !!\n");

		// ========================== 算法分析部分 ==========================
		/* 1.抽烟检测 */
		// printf("smoke_detect_run-image_size: (%d, %d)\n",image.size().width, image.size().height);
		cv::imwrite("captured_image.jpg", image);//图片输入正常，但程序卡在了下一行，继续排查原因
    	ret = smoke_detect_run(smokeCtx, image, &pResult->smoke_result);
		if(ret < 0){printf("smoke_detect faild !!\n");}
		// printf("------------------------------------------------\n");
        if(0 < pResult->smoke_result.count){
            pResult->drvState |= (0x01<<SMOKE_FLAG);//将drvState设置为1
        }else{
            pResult->drvState &=~(0x01<<SMOKE_FLAG);//将drvState设置为0
        }

        /* 2.打电话检测 */
	    ret = phonecall_detect_run(pcCtx, image, &pResult->phonecall_result);
		if(ret < 0){printf("phonecall_detect faild !!\n");}
        if(0 < pResult->phonecall_result.count){
            pResult->drvState |= (0x01<<PHONE_FLAG);
        }else{
            pResult->drvState &=~(0x01<<PHONE_FLAG);
        }

        /* 3.疲劳检测 */
		ret = face_detect_run(faceCtx, image, pResult->face_result);
		if(ret <= 0){
            std::vector<det>().swap(pResult->face_result);
			usleep(2 * 1000);
        }
        
		pResult->face_number = pResult->face_result.size();
    	for (int i = 0; i < pResult->face_number; i++) {
			int x = MAX(0, (int)(pResult->face_result[i].box.x));
			int y = MAX(0, (int)(pResult->face_result[i].box.y));
			int w = MIN((int)(pResult->face_result[i].box.width), image.cols - x);
			int h = MIN((int)(pResult->face_result[i].box.height), image.rows - y);
			int max = (w > h) ? w : h;
			// 确保max不会超出图像边界
			max = MIN(max, MIN(image.cols - x, image.rows - y));
			if(max <= 0) {
				printf("Invalid ROI size\n");
				continue;
			}
    		// 判断图像裁剪是否越界
    		if( (x < 0) || (y < 0) || ((x +max) > image.cols) || ((y +max) > image.rows) ) {
    			continue;
    		}
            
    		cv::Mat roi_img, reize_img;
    		roi_img = image(cv::Rect(x, y, max,max));
    		roi_img = roi_img.clone();

			if(roi_img.empty() || roi_img.rows <= 0 || roi_img.cols <= 0) {
				printf("Invalid ROI image\n");
				continue;
			}

    		resize(roi_img, reize_img, Size(256,256), 0, 0, INTER_AREA);
    		pResult->ratio = (float)max/256;

            std::vector<KeyPointType> keyPoints;
    		ret = face_landmark98_run(landmarkCtx, &reize_img, &keyPoints);
    		if(ret < 0){
                pResult->ratio = 0;
                std::vector<KeyPointType>().swap(keyPoints);
    			continue;
            }
            if(eyesClosing(keyPoints)||yawning(keyPoints)){
                tired_count++;
            }else{
                tired_count = 0;
            }
            if(3 <= tired_count){
                pResult->drvState |= (0x01<<TIRE_FLAG);
            }else{
                pResult->drvState &=~(0x01<<TIRE_FLAG);
            }
			// 将keyPoints重新设置为空置，以便后一次循环的使用
            std::vector<KeyPointType>().swap(keyPoints);
    	}
		
		printf("\n>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\ndriver state : ");
        if(pResult->drvState & (0x01<<SMOKE_FLAG)){printf("  [Smoking]");}
        if(pResult->drvState & (0x01<<PHONE_FLAG)){printf("  [Phone Calling]");}
        if(pResult->drvState & (0x01<<TIRE_FLAG)) {printf("  [Is tired]");}
        printf("\n");
        
        usleep(16*1000);
	}
    
	/* 人脸检测释放 */
	face_detect_release(faceCtx);
	/* 人脸关键点定位释放 */
	face_landmark98_release(landmarkCtx);
	/* 打电话检测释放 */
	phonecall_detect_release(pcCtx);
	/* 抽烟检测释放 */
	smoke_detect_release(smokeCtx);
    
	return NULL;
}

int main(int argc, char **argv)
{
	
	char *pbuf = NULL;
	int skip = 0;
	
	pthread_t mTid;
	Result_t Result;

	Mat tipsImage;
	Mat image;

	// 1.打开摄像头
	#define CAMERA_WIDTH	800
	#define CAMERA_HEIGHT	600
	#define	IMGRATIO		3
	#define	IMAGE_SIZE		(CAMERA_WIDTH*CAMERA_HEIGHT*IMGRATIO)

	cv::VideoCapture cap(45);

    // 目标分辨率: 1280x720
    int desired_width = 800;
    int desired_height = 600;
	cap.set(cv::CAP_PROP_FRAME_WIDTH, desired_width);
	cap.set(cv::CAP_PROP_FRAME_HEIGHT, desired_height);

	double actual_width = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    double actual_height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    std::cout << "尝试设置分辨率为: " << desired_width << "x" << desired_height << std::endl;
    std::cout << "摄像头实际分辨率为: " << actual_width << "x" << actual_height << std::endl;


	// ret = usbcamera_init(USB2_0, USB_DIRECT,CAMERA_WIDTH, CAMERA_HEIGHT, 0);
	if (!cap.isOpened()) {
		std::cerr << "无法打开摄像头" << std::endl;
		goto exit4;
	}

	pbuf = NULL;
	pbuf = (char *)malloc(IMAGE_SIZE);
	if (!pbuf) {
		printf("生成buffer失败！！！");
		goto exit3;
	}


	skip = 10;
	
	while(skip--){
		std::cerr << "skip: "<< skip<< std::endl;
		cap >> image; // 读取一帧

		// cv::Mat rgbImage;
		// cv::cvtColor(image, rgbImage, cv::COLOR_BGR2RGB);
		if (!image.data || image.empty()) {
			std::cerr << "无法获取有效帧数据" << std::endl;
			goto exit2;
		}
		
		size_t actualSize = image.total() * image.elemSize();
		if (actualSize > IMAGE_SIZE) {
			std::cerr << "图像数据大小超出缓冲区" << std::endl;
			goto exit2;
		}
		
		memcpy(pbuf, image.data, actualSize);
	}
	


	
	// 2.创建识别线程，以及图像互斥锁
	pthread_mutex_init(&img_lock, NULL);
    std::vector<det>().swap(Result.face_result);
    std::vector<KeyPointType>().swap(Result.keyPoints);
	Result.face_number = 0;
	Result.drvState = 0;
	CreateNormalThread(detect_thread_entry, &Result, &mTid);


	
	// 4.(取流 + 显示)循环
	while(1){
		// 4.1、取流
		pthread_mutex_lock(&img_lock);

		cap >> image; // 循环读取的第一帧
		// cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
		cv::imwrite("cap >> image.jpg", image);
		if (!image.empty() && image.data) {
			size_t actualSize = image.total() * image.elemSize();
			if (actualSize <= IMAGE_SIZE) {
				memcpy(pbuf, image.data, actualSize);
			} 
			else {
				printf("图像数据大小超出缓冲区\n");
				pthread_mutex_unlock(&img_lock);
				continue;
			}

		}		
		else{
			printf("error: %s, %d\n", __func__, __LINE__);
			pthread_mutex_unlock(&img_lock);
			continue;
		}
		algorithm_image = Mat(CAMERA_HEIGHT, CAMERA_WIDTH, CV_8UC3, pbuf);
		// printf("已执行2ssleep : usleep(2000*1000); \n");
		if (algorithm_image.empty()) {
			printf("构造图像失败\n");
			pthread_mutex_unlock(&img_lock);
			continue;
		}
		pthread_mutex_unlock(&img_lock);
		

        usleep(20*1000);

	}

/*
pthread_mutex_lock(&img_lock);
image = algorithm_image.clone();
pthread_mutex_unlock(&img_lock);
*/


exit2:
	cap.release();
	free(pbuf);
	pbuf = NULL;
	printf("无法获取帧（空帧）！！！，进入exit2退出机制");
exit3:
	cap.release();
	printf("pbuf定义内存失败！！！，进入exit3退出机制");
exit4:
	cap.release();
	printf("摄像头没有打开！！！，进入exit4退出机制");
}
