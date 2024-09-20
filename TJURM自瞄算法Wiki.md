自瞄是Robomaster比赛中视觉领域最基本且最重要的部分。本赛季，我们对自瞄算法和架构进行了如下设计和创新。

## 算法
自瞄相关算法可以分为两方面，下文将逐步分析：

- 一方面是目标（即敌方装甲板）的识别和运动分析，包括目标检测和目标追踪
- 另一方面是根据分析后的敌方运动状态，确定击打目标并提供控制信息，包括目标攻击

这两方面的算法内容相对独立，并通过目标的运动模型相互联系。

### 目标检测

神经网络方案+传统方案融合

#### 目标检测神经网络

   本赛季我们使用Yolo v5作为目标检测网络，整体结构如下图所。但进行了多方面的优化改进。

![image](https://github.com/HHgzs/TJURM-2024/blob/main/doc/wiki/yolo01.png)

首先，我们发现在测试视频上会出现前哨战附近的装甲板都会被网络判定为前哨战类别（无论该装甲板是在车上还是在前哨站上），通过Grad_CAM\[1\](基于梯度的类激活图)方法进行分析，计算output logits对于各层特征图的梯度，我们发现前哨站居然会对附近车上装甲板的分类产生影响（存在一定梯度）！

经过分析，这可能是由数据集造成的背景偏见问题，即数据集中所有的前哨站装甲板均在前哨站上，导致模型学到偏见：前哨站附近的装甲板均为前哨战类别！这一点的产生也与yolov5网络，或者说常见的目标检测网络结构有关：即存在高纬语义信息和低维特征信息之间的互通机制，这也就导致了网络其实是知道当前区域是属于前哨站的（尽管我们并没有显式的、强制的教它）。

针对这个问题，我们将数据集做了对应的处理：即将一些非前哨战的贴纸人为的贴在前哨战上，同时将前哨站的贴纸贴在车上，之后我们的模型便不再有背景偏见问题。

![image](https://github.com/HHgzs/TJURM-2024/blob/main/doc/wiki/yolo02.png)

其次，我们使用知识蒸馏方法，将无法部署到车上的高精度大模型的知识传递给小模型（yolov5x -> yolov5n），具体的细节如下：

（1）采用助教蒸馏\[2\]方法，即将模型的知识从最高的yolov5x一层一层的向yolov5n传递（这里的层数指的是不同深度与宽度的yolov5模型），从而防止由于超大模型和小模型之间特征表达能力的巨大gap而导致无法蒸馏。

（2）最初我们采用KD\[3\]方法对logits蒸馏，即通过最小化teacher和student's logits之间的KL散度来最大化teacher和student之间的互信息，同时对定位信息采用smooth L1loss，但效果并没有达到我们的预期，故通过阅读目标检测知识蒸馏领域的最新论文，采用SOTA目标检测蒸馏方法CrossKD\[4\]，提高蒸馏效果。其框架以及我们取得的效果如下图所示（可以得到和论文中一样的效果，即student超过老师，实现“青出于蓝而胜于蓝”）

![image](https://github.com/HHgzs/TJURM-2024/blob/main/doc/wiki/yolo03.png)

接着，我们在实际使用中发现，在数据集并没有错误的情况下，模型有时仍会出现误识别的情况（比如哨兵被网络判定为2号），这说明其实模型并没有学到类别之间严格的边界。于是我们采用label smoothing方法对ground truth进行soft，这种方式有利于细粒度的分类\[5\]，可以降低intra-class距离，增大inter-class距离（特别是原本距离近的，难以区分的），最终将低了模型误识别的概率。

![image](https://github.com/HHgzs/TJURM-2024/blob/main/doc/wiki/yolo04.png)

同时，我们对网络深度、宽度、输入尺寸做了对应的优化。根据RM场景的特点：相比于大家一般做的粗粒度分类（对猫、汽车、电脑等特征差距较大），RM的装甲板识别其实是细粒度分类（类别之间非常相似）。故我们认为装甲板识别其实并不需要那么多的特征维度（故可以减少网络宽度与深度），而训练和部署时的输入分辨率则越大越好，以便于网络能够捕捉到足以进行细粒度分类的特征！同时，这两种操作叠加的话，推理时间几乎不变，非常友好。

如下图所示为矩形框网络和四点网络的效果（分类稳定）：

![image](https://github.com/HHgzs/TJURM-2024/blob/main/doc/wiki/yolo05.png)

最后，我们深知，由于当前的机器学习是强数据驱动的，所以一个质量高、体量大的数据集其实非常重要，但我们毕竟是一个大学生团队，并没有像企业一样充足的人力财力物力去采集与标注数据集，于是我们将目光转向了半监督学习与主动学习领域，期望得到一个性价比最高的解决方法。其中，我们首先尝试了较为简单的主动学习，即通过已有的模型进行target domain sample的推理，得到输出的置信度，对于其中香农熵比较大（即不确定程度高，进而说明现有模型还无法将这些目标进行分类）的目标，我们进行人工干预标注，最终得到不错的效果。下一步，我们将尝试使用GAN等半监督学习方法。

> [1] Selvaraju R R, Cogswell M, Das A, et al. Grad-cam: Visual explanations from deep networks via gradient-based localization[C]//Proceedings of the IEEE international conference on computer vision. 2017: 618-626.
>
> [2] Mirzadeh S I, Farajtabar M, Li A, et al. Improved knowledge distillation via teacher assistant[C]//Proceedings of the AAAI conference on artificial intelligence. 2020, 34(04): 5191-5198.
>
> [3] Hinton G, Vinyals O, Dean J. Distilling the knowledge in a neural network[J]. arXiv preprint arXiv:1503.02531, 2015.
>
> [4]  Wang J, Chen Y, Zheng Z, et al. CrossKD: Cross-Head Knowledge Distillation for Dense Object Detection[J]. arXiv preprint arXiv:2306.11369, 2023.
>
> [5] Shen Z, Liu Z, Xu D, et al. Is label smoothing truly incompatible with knowledge distillation: An empirical study[J]. arXiv preprint arXiv:2104.00676, 2021.



#### 颜色识别

两种方法：HSV颜色域下识别、RGB通道相减颜色识别。HSV识别近点、RGB识别远点通常效果较好，通过拟合函数判断并使用效果更好的方式来识别。

**通过HSV转换识别：**

获取神经网络传回的装甲板图像，并由RGB域转换成HSV域。此时找到灯条所在的区域并对每个像素点的HSV颜色特征判断颜色：

![image](https://github.com/HHgzs/TJURM-2024/blob/main/doc/wiki/hsv%E8%A1%A8.jpg)

然后就可以统计颜色点数量，并根据红蓝紫灯条不同的数据特征进行颜色分类识别。

**通过RGB通道相减识别：**

根据神经网络传回的装甲板及灯条区域，解算区域中RGB的均值，并根据RB相减的特征值以及G通道不同的特征值综合设定阈值，进行识别。



#### 特征点查找

为实现装甲板空间位置的解算，我们需要在装甲板像素图像上寻找具有旋转不变性和尺度不变性的特征点。对于装甲板来说，最容易获取的特征点即两侧灯条的端点。

在传统算法中，通常通过色彩空间转换和二值化，将灯条图像转换为二值图，并使用轮廓查找算法，得到灯条轮廓，并通过轮廓拟合直线及最小外接旋转矩形。然后，使用直线与外接旋转矩形求交点，得到灯条的两个顶点。接着，通过匹配算法获得最佳的灯条匹配结果，从而获得装甲板的四个特征点。最后使用pnp函数结算得到装甲板的空间坐标

![image](https://github.com/HHgzs/TJURM-2024/blob/main/doc/wiki/%E7%81%AF%E6%9D%A1.png)

然而由于相机镜头无法将亮度较高的灯条区域边缘拍摄得锐利清晰，灯条的高光区域在图像中相比于其真实端点有一定的扩散，因此我们采取计算灯条端点灰度值的重心的方法，即计算灯条端点一定区域内像素亮度值的平均中心，从而可以取得较为稳定的灯条端点。



### 目标追踪

在Robomaster比赛中，目标（即装甲板）通常存在两种形式的运动：包括平移和旋转，以及两种运动形式的组合。

为实现对目标运动的高效拟合，我们采用扩展卡尔曼算法，这也是在众多RM的自瞄中普遍使用的一种算法。

卡尔曼滤波在线性，噪声满足正态分布的系统中具有较好的表现。下面是卡尔曼滤波的基本形式。由于卡尔曼滤波的通识性，这一经典的算法原理与推导我们不再做过多赘述。

**预测：**


$$\hat{x}_k' = A_k\hat{x} \ _{k-1} + B_ku_k$$

$$P_k'=A_kP_{k-1}A_k^T+Q_k$$

**更新：**

$$
\begin{matrix}
\displaystyle{K_k=\frac{P_k'H_k^T}{H_kP_k'H_k^T+R_k}} \\
\hat{x}_k=\hat{x}_k'+K_k(z_k-H_k\hat{x}_k') \\
P_k=P_k'-K_kH_kP_k'
\end{matrix}
$$

扩展卡尔曼滤波器与卡尔曼滤波器基本一致，为使用矩阵实现非线性拟合，需要对非线性函数使用其一阶泰勒展开替代取近似。对于扩展卡尔曼中的系统矩阵A和输出矩阵H，则对其求偏导后的雅可比矩阵表示：

$$
A = \begin{bmatrix}
\frac{\partial f_1}{\partial x_1} & \frac{\partial f_1}{\partial x_2} & \dots  & \frac{\partial f_1}{\partial x_m} \\
\frac{\partial f_2}{\partial x_1} & \frac{\partial f_2}{\partial x_2} & \dots  & \frac{\partial f_2}{\partial x_m} \\
\vdots & \vdots  & \ddots  & \vdots \\
\frac{\partial f_m}{\partial x_1} & \frac{\partial f_m}{\partial x_2} & \dots  & \frac{\partial f_m}{\partial x_m}
\end{bmatrix}
$$

$$
H = \begin{bmatrix}
\frac{\partial h_1}{\partial x_1} & \frac{\partial h_1}{\partial x_2} & \dots  & \frac{\partial h_1}{\partial x_m} \\
\frac{\partial h_2}{\partial x_1} & \frac{\partial h_2}{\partial x_2} & \dots  & \frac{\partial h_2}{\partial x_m} \\
\vdots & \vdots  & \ddots  & \vdots \\
\frac{\partial h_n}{\partial x_1} & \frac{\partial h_n}{\partial x_2} & \dots  & \frac{\partial h_n}{\partial x_m}
\end{bmatrix}
$$



#### EKF模型

为实现对不同运动状态的装甲板目标都进行精准拟合，我们使用了两种运动模型来实现运动拟合。

**模型一：** 单板变速运动模型

在本模型中，$x, y, z, theta$具有相同的定义，均代表装甲板中心的坐标，以及装甲板向心侧的法向量在水平面的投影角度。

- 模型参数

$$
X = [x, y, z, \theta, v_x, v_y, v_z, \omega, a_x, a_y, \beta]^T
$$

$$
Z = [x, y, z, \theta]
$$

- 预测函数

$$
\begin{align}
x' & = x + v_x \cdot t + a_x \cdot t^2 \\
y' & = y + v_y \cdot t + a_y \cdot t^2 \\
z' & = z + v_z \cdot t \\
\theta' & = \theta + \omega \cdot t + \beta \cdot t^2  \\
v_x' & = v_x + a_x \cdot t \\
v_y' & = v_y + a_y \cdot t \\
v_z' & = v_z \\
\omega' & = \omega + \beta \cdot t \\
a_x' & = a_x \\
a_y' & = a_y \\
\beta' &= \beta \\
\end{align}
$$

- 转换函数

$$
\begin{align}
x & = x \\
y & = y \\
z & = z \\
\theta & = \theta
\end{align}
$$


**模型二：**以单板为输入的车辆中心匀速旋转平移运动模型

在本模型中，预测参数与观测参数对于 $x, y, z$ 的定义有所不同，在预测参数中， $x, y, z$ 代表车辆中心坐标，而在观测参数中， $x, y, z$ 代表装甲板中心坐标，因此在转换函数中，需要通过 $\theta , r$ 两参数对坐标的形式进行转换

- 模型参数

$$
X = [ x_c, y_c, z_c, \theta, v_{xc}, v_{yc}, v_{zc}, \omega, r]^T
$$

$$
Z = [x_a, y_a, z_a, \theta]
$$

- 预测函数

$$
\begin{align}
x_c' & = x_c + v_{xc} \cdot t \\
y_c' & = y_c + v_{yc} \cdot t \\
z_c' & = z_c + v_{zc} \cdot t\\
\theta' & = \theta + \omega \cdot t \\
v_{xc}' & = v_{xc} \\
v_{yc}' & = v_{yc} \\
v_{zc}' & = v_{zc} \\
\omega' & = \omega \\
r' & = r
\end{align}
$$

- 转换函数

$$
\begin{align}
x_a & = x_c - r \cdot cos \theta \\
y_a & = y_c - r \cdot sin \theta \\
z_a & = z_c \\
\theta & = \theta\\
\end{align}
$$


### 目标攻击

#### 延迟体系

为精确测算攻击目标的运动状态与精准击打装甲板，我们需要对程序运行所涉及的延迟进行精确的分析预测算。对此，我们做出如下定义：

对于观测部分，具有如下延迟：

- 采图延迟：从一张图片的光信号进入CMOS，到其作为数据采集到计算机Buffer的延迟
- 取图延迟：从图片进入Buffer，到其被自瞄算法取出，开始进入自瞄流水线的时间
- 计算延迟：一张图片从进入自瞄流水线，经过流水线各级，直到其坐标信息更新模型的时间

对于攻击部分，具有如下延迟：

- 信号延迟：信息从视觉自瞄算法出发，到电控接收的时间，包括旋转信号与发弹信号
- 旋转延迟：从电控程序接收到旋转信息，到其控制云台旋转到目标位置的时间
- 发弹延迟：发弹信号由电控接收，直到其控制子弹飞出发射机构
- 飞行延迟：即子弹通过发弹机构，到子弹打中目标装甲板的时间


|延迟类型 | 延迟时长 | 是否忽略|
|-- | -- | --|
|采图延迟 | 1ms | 忽略|
|取图延迟 | 1ms | 忽略|
|计算延迟 | 10ms | 忽略|
|信号延迟 | 1ms | 忽略|
|旋转延迟 | 20ms - 200ms | 不可忽略|
|发弹延迟 | 50ms - 100ms | 不可忽略|
|飞行延迟 | 50ms - 250ms | 不可忽略|



## 架构

### 自瞄架构图

![image](https://github.com/HHgzs/TJURM-2024/blob/main/doc/wiki/%E8%87%AA%E7%9E%84%E6%A1%86%E6%9E%B6.png)

### 系统框图

![image](https://github.com/HHgzs/TJURM-2024/blob/main/doc/wiki/%E7%B3%BB%E7%BB%9F%E6%A1%86%E5%9B%BE.png)

### 数据流图

#### 数据流流入模型

![image](https://github.com/HHgzs/TJURM-2024/blob/main/doc/wiki/%E6%95%B0%E6%8D%AE%E6%B5%81%E6%B5%81%E5%85%A5%E6%A8%A1%E5%9E%8B.png)


#### 数据流流出模型

![image](https://github.com/HHgzs/TJURM-2024/blob/main/doc/wiki/%E6%95%B0%E6%8D%AE%E6%B5%81%E6%B5%81%E5%87%BA%E6%A8%A1%E5%9E%8B.png)


### RoadMap

![image](https://github.com/HHgzs/TJURM-2024/blob/main/doc/wiki/RoadMap.png)







