1、交叉熵计算
    
    1) 方法一
    loss1 = tf.losses.sparse_softmax_cross_entropy(logits=logits, labels=self.y) 
    说明：labels和方法三有区别，labels必须是`int32`或者`int64`类型，shape是`[batch_size]`，还有不需要reduce_mean操作.

    2) 方法二
    y_onehot = tf.one_hot(self.y, depth=3)
    loss2 = tf.reduce_mean(-tf.reduce_sum(y_onehot * tf.log(tf.nn.softmax(logits)), [1]))
    说明：直接按交叉熵的定义计算的，计算不是数值稳定的，直接使用会出现问题，根据具体情况分析使用，建议使用tensorflow api.

    3） 方法三
    loss3 = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(logits=logits, labels=y_onehot))
    说明：数值稳定的，注意和方法一的区别，labels是onehot的结果，shape是`[batch_size, num_classes]`,还有个参数可以用作平滑onehot的labels平滑的参数label_smoothing，实践证明在nnlm中能取得更好效果.

2、直接赋值的坑

1） 代码1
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
2） 代码2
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