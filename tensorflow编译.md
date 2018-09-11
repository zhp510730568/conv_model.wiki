针对不同cuda版本和cudnn版本，编译tensorflow源码的坑太多了。github找到了一个使用docker容器编译的repo，脚本写的太好了，一次性就能编译通过，地址是：https://github.com/ghostplant/tensorflow-cuda-optimized
，也可以直接下载已编译好的release版本。

遇到的坑：

1）安装Tensorflow过程pip安装报错"{finename}.whl is not a supported wheel on this platform"：这个错误主要是因为编译的目标python版本和pip绑定的python不匹配导致的，这点比较坑。

2）安装完成后，执行命令nvidia-smi报错"Failed to initialize NVML: Driver/library version mismatch":一直纳闷cuda驱动没动过，为啥安装完tensorflow就报这个错误，stackoverflow解释是"tell us the Nvidia driver kernel module (kmod) have a wrong version, so we should unload this driver, and then load the correct version of kmod",实际重启就会重新加载，也可以不重启手动加载，但是比较麻烦。

环境变量： export CUDA_VISIBLE_DEVICES=0

stackoverflow:https://stackoverflow.com/questions/43022843/nvidia-nvml-driver-library-version-mismatch

3）测试设备可用时，报出警告信息"failed call to cuInit: CUDA_ERROR_NO_DEVICE"：这个和错误2）可能是一个原因导致，驱动加载失败，设备处于不可用状态，重启后就可以使用了.
```
#! /usr/bin/python

import tensorflow as tf
cons1 = tf.constant([[1.0, 1,0], [2.0, 2.0]], dtype=tf.float32)
cons2 = tf.constant([[1.0, 1,0], [2.0, 2.0]], dtype=tf.float32)

with tf.device("/GPU:0"):
    result=tf.matmul(cons1, cons2)

config=tf.ConfigProto(log_device_placement=True,allow_soft_placement=True)
with tf.Session(config=config) as sess:
    print(sess.run(result))
```