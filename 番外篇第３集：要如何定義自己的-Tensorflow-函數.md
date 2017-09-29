

## ● TensorFlow 是包裝語言
個人認為 Tensorflow 比較像是一種包裝語言(API大全)
架構在 Python, Java, C, Go 語言之上
所以 Tensorflow 沒有自己的語法

但程式語言的共同性是：
都有 function 功能，這就足以滿足 Tensorflow 的需求

<br>

## ● 比如，在 2 維空間中，計算兩個點的直線距離 (歐氏距離)，如 [1,2] 到 [5,6] 的距離

► 用大家都會的 Java 語言來思考
```java
public class Main {
 
    static class Point {
        float x;
        float y;
        Point(float x, float y) {
            this.x = x;
            this.y = y;
        }
    }

    public static double distance(Point p1, Point p2) {
        float dx = p1.x - p2.x;
        float dy = p1.y - p2.y;
        return Math.sqrt(dx * dx + dy * dy);
    }

    public static void main(String[] args) {
        Point p1 = new Point(1, 2);
        Point p2 = new Point(5, 6);
        // 計算 p1 到 p2 的直線距離＝5.656854249492381
        System.out.println(distance(p1, p2)); 
    }
}
```


► 改用大家都不會的 Python based 的 TensorFlow 語言來思考
```python
# 匯入 tensorflow 套件，並使用 tf 簡稱
import tensorflow as tf

# 定義 2 維空間的點：
point1 = tf.placeholder(dtype=tf.float32, shape=2);
point2 = tf.placeholder(dtype=tf.float32, shape=2);
# -------------------------------------------------
# placeholder 是外界傳遞參數給 tensorflow 的用法
# placeholder 意思是預留位置，以便之後可以帶入參數
# 可視為函數的引數 argument，這樣大家應該比較容易理解吧
#
# 各位應該都有在網頁上輸入帳號、密碼
# 帳號欄位，有時候會寫著:「請輸入您的Email」並用灰色呈現
# 這就是 placeholder
#
# 所以，這邊 placeholder 所扮演的角色
# 就像是 tensorflow 的 contact window
# -------------------------------------------------

# 計算歐式距離的公式:
# sqrt((p1.x - p2.x)^2 + (p1.y - p2.y)^2)

# 計算 x 軸上的距離
# op 表示 operation (相當於函數)
dx_op = tf.subtract(point1[0], point2[0])

# 計算 y 軸上的距離
# op 表示 operation (相當於函數)
dy_op = tf.subtract(point1[1], point2[1])

# 直角三角形，計算斜邊長度 c = sqrt(a^2 + b^2)
square_op = tf.add(
    tf.multiply(dx_op, dx_op),
    tf.multiply(dy_op, dy_op))
dist_op = tf.sqrt(square_op)

# dist_op 就是 計算兩點歐式距離的 tensorflow 函數

# ===========================================
# 要怎麽呼叫 tensorflow 函式：dist_op？
# ===========================================
## 建立自己的運算環境
tf.InteractiveSession()

## 把參數帶入 dist_op
## feed_dict 就是要餵食 key/value 序對的集合
## 將 [1,2] 傳給 point1
## 將 [5,6] 傳給 point2
dist_op.eval(feed_dict={point1: [1,2], point2:[5,6]})  # 5.6568542

# 也可以：
## 把 dx 印出來(x 軸的差距）
dx_op.eval(feed_dict={point1: [1,2], point2:[5,6]}) # -4

## 把 dy 印出來(y 軸的差距）
dy_op.eval(feed_dict={point1: [1,2], point2:[5,6]}) # -4
```

所以，Tensorflow 本身就是由一堆 OP 組成（或由一堆節點組成）
一個節點串一個節點，形成巨大的 graph

<br>

## [官方定義] TensorFlow 是什麼：
```
TensorFlow is a programming system in which you represent computations as graphs. Nodes in the graph are called ops (short for operations). An op takes zero or more Tensors, performs some computation, and produces zero or more Tensors.

TensorFlow 是一個程式設計系統，其中計算是以圖形來表示。 圖中的節點稱為 op (操作operation 的縮寫)。 一個節點 op 可以輸入零個或多個張量，執行一些計算，並產生零個或多個張量。（如附件所示）
```
![](https://github.com/tsungjung411/talk/blob/master/images/00001.jpg)

<br>

對 TensorFlow 剛入門，若有寫錯，麻煩各位先進不吝指教