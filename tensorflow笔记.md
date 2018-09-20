# 1、交叉熵计算

## 1) 方法一
    loss1 = tf.losses.sparse_softmax_cross_entropy(logits=logits, labels=self.y) 
    说明：labels和方法三有区别，labels必须是`int32`或者`int64`类型，shape是`[batch_size]`，还有不需要reduce_mean操作.

## 2) 方法二
    y_onehot = tf.one_hot(self.y, depth=3)
    loss2 = tf.reduce_mean(-tf.reduce_sum(y_onehot * tf.log(tf.nn.softmax(logits)), [1]))
    说明：直接按交叉熵的定义计算的，计算不是数值稳定的，直接使用会出现问题，根据具体情况分析使用，建议使用tensorflow api.

## 3） 方法三
    loss3 = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(logits=logits, labels=y_onehot))
    说明：数值稳定的，注意和方法一的区别，labels是onehot的结果，shape是`[batch_size, num_classes]`,还有个参数可以用作平滑onehot的labels平滑的参数label_smoothing，实践证明在nnlm中能取得更好效果.

# 2、直接赋值的坑

## 1） 代码1
```
import tensorflow as tf

x = tf.Variable(0.0)
tf.summary.histogram(name='variable_x', values=x)
x_plus_1 = tf.assign_add(x, 1, name='add')

with tf.control_dependencies([x_plus_1]):
    y = x
    tf.summary.histogram(name='variable1', values=y)
init = tf.initialize_all_variables()
merge_op = tf.summary.merge_all()

with tf.Session() as session:
    init.run()
    writer = tf.summary.FileWriter('./logdir', session.graph)
    for i in range(5):
        # merge = session.run(merge_op)
        # writer.add_summary(merge, i)
        print(y.eval())
    print(x.eval())
output:
1.0
2.0
3.0
4.0
5.0
```
## 2） 代码2
```
import tensorflow as tf

x = tf.Variable(0.0)
tf.summary.histogram(name='variable_x', values=x)
x_plus_1 = tf.assign_add(x, 1, name='add')

with tf.control_dependencies([x_plus_1]):
    y = x
    # tf.summary.histogram(name='variable1', values=y)
init = tf.initialize_all_variables()
merge_op = tf.summary.merge_all()

with tf.Session() as session:
    init.run()
    writer = tf.summary.FileWriter('./logdir', session.graph)
    for i in range(5):
        merge = session.run(merge_op)
        writer.add_summary(merge, i)
        print(y.eval())
    print(x.eval())
1.0
2.0
3.0
4.0
5.0
```
说明：
俩结果不一样，可以测试下，第二个control_dependencies上下文中，很奇怪，第二个有解释是y=x没有在graph添加节点，但是tensorboard显示的有，这个原因显然是错误的，更奇怪的是tf.summary操作会使y=x执行一次，不知道内部有什么，如果y=x改为y=tf.identity(x)，y的结果会翻倍。这类操作很容易犯错误，构建图需要格外注意

# 3、tf.data数据pipeline流

feed_dict是导入训练数据效率最低的方法，推荐使用输入pipeline，即dataset提高效率。前端时间跑densenet网络，GPU利用率时高时低，交替间隔比较大，以为GPU出啥故障了，数据集替换成cifar10数据集，发现利用率很稳定，怀疑就是feed数据的速度跟不上GPU的处理速度，导致GPU吃不饱。

之前熟悉过新的数据pipeline流，即tf.data，现在有需求了，就深入学习了下，从文档到google，然后是源码中的单元测试，几乎都学习了一遍，算是有比较深入了解，之后详细测试了feed_dict和dataset的速度差异，速度差别不是一般的大，dataset从读取原始图像到喂到网络进行训练速度比feed_dict提高了好几倍，而且处理流组合起来很爽，还支持flatmap操作，这是要爽到爆。tf.data是一个比较完善的数据流处理框架，可以处理各种数据源的数据，而且非常灵活，比queue要好用的多，从数据源到对接训练网络非常方便。下面是pipeline设置的正确顺序：
```
不同转换操作的顺序:
    1) create the dataset
    2) shuffle (with a big enough buffer size)
    3) repeat
    4) map with the actual work (preprocessing, augmentation…) using multiple parallel calls
    5) batch
    6) prefetch
```

下面是一个完整的demo，该demo从原始数据文件读取json格式的数据，处理json比较蛋疼，这里借助了py_func函数包装一个本地函数，其中，该数据源是challenger.ai一个机器翻译比赛的数据，经过转换后的格式，格式如下所示:
```
{"SenID": "NA", "ChnSen": [0, 11, 39, 1051, 1091, 3207, 164, 671, 426, 78, 105, 12, 4, 1257, 2420, 563, 74, 2], "EngSen": [0, 123, 2358, 11, 764, 32, 17891, 19407, 25, 19863, 47, 112, 19842, 3268, 2], "DocID": "NA"}
```
处理代码如下：
```
import numpy as np
import json

import tensorflow as tf
from tensorflow.python.data.ops.dataset_ops import Dataset
from tensorflow.python.client.session import Session
from tensorflow.python.keras.preprocessing import sequence

def map_fn(sentence):
    m = json.loads(sentence.decode(encoding = "utf-8"))
    arr =sequence.pad_sequences(np.array([m['ChnSen']]), maxlen=100, padding='post')
    print('shape: ', type(arr))
    return arr[0].astype(np.float32)

file_dataset = tf.data.TextLineDataset('../data/dataset.txt')

    file_dataset=file_dataset.shuffle(buffer_size=100)\
                             .repeat()\
                             .map(map_func=lambda sentence: tf.py_func(map_fn, [sentence], tf.float32), num_parallel_calls=2)\
                             .batch(128)\
                             .prefetch(buffer_size=128 * 5)
    init_op = file_dataset.make_initializable_iterator(shared_name='train_dataset')

    next_batch=init_op.get_next()
    # next_batch = tf.cast(next_batch, dtype=tf.float32)
    var1 = tf.get_variable(shape=[100, 100], dtype=tf.float32, name='var1')
    result = tf.matmul(next_batch, var1)

    with Session() as sess:
        sess.run(init_op.initializer)
        sess.run(tf.global_variables_initializer())
        import time
        start_time = time.time()
        for _ in range(1):
            batch = sess.run(result)
            print(batch)
        print('delay time: %d' % (time.time() - start_time))
```

# 4、tf.stop_gradient(input, name=None)
截断input依赖的变量梯度的后向传播。数据流图中，正向传播是正常计算，但后向传播中，在数据流图中input之前的变量的梯度都不会向后传播，就相当于把input的输出当做常量。用途是微调模型，比如分类网络中，softmax之前的层加操作tf.stop_gradient,微调线性模型曾。最后的理解方法是画图，研算梯度传播，然后计算正常传播变量和被截断变量的梯度结果。下面是几个很好的demo：
'''
saver = tf.train.import_meta_graph('vgg.meta')
# 访问计算图
graph = tf.get_default_graph()
## Prepare the feed_dict for feeding data for fine-tuning 
 

fc7= graph.get_tensor_by_name('fc7:0') # 微调之后的层
 

fc7 = tf.stop_gradient(fc7) # 改变最后线性模型曾的梯度
fc7_shape= fc7.get_shape().as_list()
 
new_outputs=2
weights = tf.Variable(tf.truncated_normal([fc7_shape[3], num_outputs], stddev=0.05))
biases = tf.Variable(tf.constant(0.05, shape=[num_outputs]))
output = tf.matmul(fc7, weights) + biases
pred = tf.nn.softmax(output)
'''

'''
import tensorflow as tf

w1 = tf.Variable(2.0)
w2 = tf.Variable(2.0)
a = tf.multiply(w1, 3.0)
a_stoped = tf.stop_gradient(a)

# b=w1*3.0*w2
b = tf.multiply(a_stoped, w2)

opt = tf.train.GradientDescentOptimizer(0.1)

gradients = tf.gradients(b, xs=tf.trainable_variables())

tf.summary.histogram(gradients[0].name, gradients[0])
train_op = opt.apply_gradients(zip(gradients, tf.trainable_variables()))

print(gradients)
with tf.Session() as sess:
    tf.global_variables_initializer().run()
    print(sess.run(train_op))
    print(sess.run([w1, w2]))
'''

'''
#wrong
import tensorflow as tf

w1 = tf.Variable([[1,2]])
w2 = tf.Variable([[3,4]])

res = tf.matmul(w1, [[2],[1]])

grads = tf.gradients(res,[w1,w2])

with tf.Session() as sess:
    tf.global_variables_initializer().run()
    re = sess.run(grads)
    print(re)
'''