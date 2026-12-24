# Title (Fredrik Svanström, 2021)

**Citation:
Link / DOI: https://arxiv.org/abs/2007.07396 (the PDF is not stored here, because its licence lets only arXiv share it)
Read on:** 05/12/2026

## Problem

Drone misuse creates safety and security risks, so drones need to be detected and tracked automatically. This is hard because a distant drone covers only a few pixels and is easy to confuse with birds, airplanes or helicopters, and because each sensor has blind spots. The authors build a multi-sensor system and compare thermal IR, visible and acoustic detection on the same data. They also release the first public thermal and visible drone dataset.

## Method

The system uses a thermal camera (IRcam) and a video camera in visible range as primary sensors for detection. The thermal infrared camera is FLIR Breach PTQ-136 using the Boson 320x256 pixels detector (Y16 with 16-bit grey scale)



The IRcam and Vcam workers are similar in their basic structure running a trained YOLO v2 detector and classifier. The information sent to the main script is the class of the detected target, the detection confidence, and the horizontal and vertical offsets in degrees fron the center of the image. The latter information is used by the main script to calculate servo commands when an object is being tracked by the system.

&#x20;

YOLO provides an array of class labels, detection confidence, and bounding boxes of detected objects. It gives multiple boxes for the same obkect and the strongest one is given, which is chosen as the box of the highest IoU (Intersection over Union) with the annotations in the training data. The chosen bounding box should also have minimum IoU with the training object that it is supposed to detect in order to be assigned to a class. IoU of 0.5 is employed, and a threshold to the detection confidence can be also imposed, so bounding boxes with small confidence can be rejected even if their IoU is above 0.5. 









## Data

650 videos 365 IR and 285 visible with a total of 203328 annotated images. 

The IR videos has a resolutuion of 320x265 pixles. 

The greatest sensor-to-target distance for a drone in the dataset is 200m. 

The video set has been divided into three category bins (Close, Medium, Distant). 

The standard Detect, Recognize, and Identify (DRI) requirements is used to chose the boarders between the three categories.

Close bin: From 0m to a distance where the target is 15 pixels wide in the IRcam image (requirement for 'Identification' e.g. The specific drone model)

Medium bin: From where the target is from 15, and down to 5 pixels (requirement for 'recognition' of the target e.g. a drone and not another object)

Distant binn is beyond that (requirement for 'detection', e.g. there is something)



256x256 input images, 4 classes 

The detector is trained with the 120 available clips of about 10 seconds each (37428 frames in total) during 5 epochs in a computer 

Used Nvidia GeForce RTX2070 \*GB GPU

SGDM is used as optimizer with an initial learning rate of 0.001. 

## Key numbers

|Metric|Value|Condition|
|-|-|-|
||||

## Limitations

## Relevance to IRDDS

They used IRcam and YOLO. 

365 IR vidios are available with 10 seconds each. 

The resolution of the camera is 320x265 pixels. 

The video set is divided into three catagories Close, Meduim, Distant. 

The largest distance is 200m 

A common false alarms of the IRcam detector is small clouds and edges of large clouds lit up by the sun.



The author suggests using YOLO v3 since it is more efficient in detecting small objects. 



Further research could be implement a distance estimation function to the target based on the output from the detecotrs. 







