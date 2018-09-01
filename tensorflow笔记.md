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