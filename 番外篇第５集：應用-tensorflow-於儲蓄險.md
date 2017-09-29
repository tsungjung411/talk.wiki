
**當有人介紹「儲蓄險」給你的時候，要如何用 TensorFlow 來分析年化報酬率？**

<br>

## **問題：** ##
假設，我拿到一份六年期儲蓄險，每年投入金額 P=50000(台幣)，六年後到期，可以領回 F=321714

已知 P, F，試問：投資報酬率為多少？

<br>

## **複利基礎知識：** ##
- 今天 1 塊錢，年利率為 1%
- 明年的今天， 1 塊錢會變大為
```letex
1 + 1x1% = 1(1+1%) = 1.01
```
- 若茲生的利息，會加入本金再循環利息
- 再繼續放一年(利率不變)， 1.01 塊錢會變大為
```letex
1.01 + 1.01x1% = 1.01(1+1%) = 1.0201
```
- 複利計算方式：
```
FV = PV (1+r)^n
```
 - 其中
    - PV 為 Present Value (現值, 期初本金)
    - FV 為 Future Value (終值, 期末終值)
    - r 為利率
    - n 為期數

　
## **方程式：** ##
假設，我拿到一份六年期儲蓄險，每年投入金額 P=50000(台幣)，六年後到期，可以領回 F=321714

- 第一年的投資，六年後終值為：50000x(1+r)^6
- 第二年的投資，六年後終值為：50000x(1+r)^5
- 第三年的投資，六年後終值為：50000x(1+r)^4
- 第四年的投資，六年後終值為：50000x(1+r)^3
- 第五年的投資，六年後終值為：50000x(1+r)^2
- 第六年的投資，六年後終值為：50000x(1+r)^1

```latex
FV = 50000x(1+r)^6 + 50000x(1+r)^5 + 50000x(1+r)^4 + 50000x(1+r)^3 + 50000x(1+r)^2 + 50000x(1+r)^1
```
預期，我可以領回 FV = 321714，只是不知道 r 到底是多少，不知道該儲蓄險 是不是值得投資？

透過 Google 查看方程式的長相

![](https://github.com/tsungjung411/talk/blob/master/images/00005.jpg)
![](https://github.com/tsungjung411/talk/blob/master/images/00006.jpg)

<br>

# *重點是，我不會解 一元六次方程式* #
## **運用 Tensorflow：** ##
第一步：定義問題
```python
# 匯入 tensorflow 套件，並使用 tf 簡稱
import tensorflow as tf

# 給予「現值PV」、「目標-終值FV」
PV = 50000
target_FV = 321714

# 「利率 r」(以銀行一年期定存當作預設值)
r = tf.Variable(0.01, dtype=tf.float64)

# 定義 cost 函數：
# 當 r 逼近目標值時，FV 算出來的值就會逼近於 target_FV
# 此時，diff 值就會逼近於 0
FV = PV*(1+r)**1 + PV*(1+r)**2 + PV*(1+r)**3 + PV*(1+r)**4 + PV*(1+r)**5 + PV*(1+r)**6
diff = FV - target_FV

# diff 有正負值問題，所以取平方，消去負數問題
# 於是，就可以透過最佳化函數，來求最小值
cost_op = tf.square(diff)
```

<br>

第二步：尋求最小值
```python
# 使用最佳化函數來尋找最低點，預期應該會有兩個低點，如圖一所示
optimizer = tf.train.AdamOptimizer()
train_op = optimizer.minimize(cost_op)
```

<br>

第三步：開始運算
```python
# 建立自己的運算環境，變數都會儲存在 session 中
session = tf.InteractiveSession()

# 初始化變數 r, diff, cost_op，及相關節點
tf.global_variables_initializer().run();

# 開始尋找最低點
print "r={}, cost_op={}".format(r.eval(), cost_op.eval())
for i in range(500):
   train_op.run();
   print "STEP-{}: r={}, cost_op={}".format(i, r.eval(), cost_op.eval())
```

<br>

執行結果：
```
STEP-0: r=0.0110000000475, cost_op=99000614.8573
STEP-1: r=0.0119961300142, cost_op=78556014.509
STEP-2: r=0.0129850694066, cost_op=60539986.1554
...

STEP-499: r=0.0199998492842, cost_op=6.1775468096e-16
```
原來這份「儲蓄險」的投資報酬率(年化報酬率)為 2% (1.99998%)

所以，我們就可以把所有的儲蓄險商品，計算出各自的投資報酬率，買最高的那份就對了！