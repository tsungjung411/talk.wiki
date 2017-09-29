
利變型儲蓄險的報酬率，都比台幣定存高，甚至高達 3.X%(如外幣儲蓄險)

到底是怎麽回事？如何用 Tensorflow 分析？

讓我們繼續看下去...

<br>

## **租金報酬率**
* [2017/04/25 店面太貴 雙北只有7區投報率逾3%](http://estate.ltn.com.tw/article/2929)
* [2016/03/11 大台北套房跌價 租金投報2.5%成主流](http://www.epochtimes.com/b5/16/3/11/n4660424.htm)
* [2015/04/28 雙北市租屋熱區 淡水投報率3.1%奪冠](http://www.ettoday.net/news/20150428/499295.htm)
* [2014/08/09 台北租金投報率1.645％ 亞洲最低](http://www.chinatimes.com/newspapers/20140809000648-260110)

不管是
* 「租金報酬率」
* 「投資報酬率」
* 「投報率」
* 「年化報酬率」
* 「年化收益率」

都可以用 「ROI (Return On Investment)」直接稱呼它。

從上面可以看出：<br>
出租店面或是租屋的 ROI，更好一點就 3％ 以上

但是投資這些東西，<br>
在一開始的時候，必須要有雄厚的成本才可以買房。<br>
在換人承租時，可能還需要重新裝潢、整修，<br>
會產生房屋修繕費用，以及房東花費額外精神在管理方面<br>

<br>

## **如果投資「外幣儲蓄險」會面臨哪些好處？**
- 不用像包租公/包租婆那樣，需要具備雄厚的資本
  - 買不起大立光股票，就買零股的概念
- 不用繳交二代健保費用
  - 產生的利息(生存滿期金)，是免稅的
- 稅賦問題：
  - [所得稅法](http://db.lawbank.com.tw/FLAW/FLAWDOC04.aspx?lsid=FL005935&lno=4&ldate=19801230)
    - 第 4 條　左列各種所得，免納所得稅：
    - 七、人身保險、勞工保險及軍、公、教保險之保險給付。
  - [保險法](http://www.lawbank.com.tw/treatise/lawrela.aspx?lsid=FL006746&ldate=20120606&lno=16,54,105,106,108,111,112,113,121)
    - 第112條　保險金額約定於被保險人死亡時給付於其所指定之受益人者，其金額不得作為被保險人之遺產。
    - 第113條　死亡保險契約未指定受益人者，其保險金額作為被保險人遺產。
  - 但仍有[「遺產稅」或是「贈與稅」問題](http://en1000g.shop2000.com.tw/product/p12734244)
- 比定存高
- 放著就不管，懶人投資

<br>

## **如何用 Tensorflow 分析?**
上一篇有提到：如何用 Tensorflow 分析儲蓄險<br>
如果還沒看過，可以前往觀看<br>

這一篇跟上一篇的差別，在於 "利率是變動的"<br>

多半的儲蓄險，即使放滿六年、七年，仍然可以繼續放著生利息<br>
放越久，年化利率就越高<br>
也就是每年的利率會往上升，趨近於「宣告利率」<br>

所以，我們需要將上一篇介紹的方法，<br>
打包成一個函數，方便計算不同期數的 ROI<br>

```python
# 匯入 tensorflow 套件，並使用 tf 簡稱
import tensorflow as tf


# 第一步：實作求 ROI 的函數
'''
# 匯入 tensorflow 套件，並使用 tf 簡稱
import tensorflow as tf


# 第一步：實作求 ROI 的函數
'''
input:
    pv: Present Value (現值, 期初本金)
    
    target_fv: 預期的 Future Value (終值, 期末終值)
    
    nper: n-period (期數)
        以年為單位，每年投入，持續投入幾年
        一般儲蓄險，有6年, 7年, 10年為單位
        
    hper: hold-period (持有期數)
        以年為單位，儲蓄險要放幾年才解約?

output:
    roi: Return On Investment (投資報酬率)
'''
def eval_roi(session, pv, target_fv, nper, hper):
    
    # 「利率 r」(以銀行一年期定存當作預設值)
    r = tf.Variable(0.01, dtype = tf.float64)
    
    # 定義 cost 函數：
    # 當 r 逼近目標值時，FV 算出來的值就會逼近於 target_FV
    # 此時，diff 值就會逼近於 0
    fv = 0
    
    # 每年投入 pv, 持續投入 nper(=3) 年
    # 第一年: fv1 = pv x (1 + r)
    #
    # 第二年: fv2 = (fv1 + pv) x (1 + r)
    #        第一年末終值 + 第二年初本金，一起投資
    #
    # 第三年: fv3 = (fv2 + pv) x (1 + r)
    #        第二年末終值 + 第三年初本金，一起投資
    #
    # 以此類推
    for n in range(1, min(nper, hper) + 1):
        # 上一年度末的終值 + 這一年度初的本金
        fv = (fv + pv) * (1 + r)
    
    # 不在投資，但繼續持有
    for n in range(min(nper, hper) + 1, hper + 1):
        # 每年滾利息
        fv = fv * (1 + r)
    
    # 離目標的差距
    diff = fv - target_fv
    
    # diff 有正負值問題，所以取平方，消去負數問題
    # 於是，就可以透過最佳化函數，來求最小值
    cost_op = tf.square(diff)
    
    # 尋求最小值
    # 使用最佳化函數來尋找最低點
    optimizer = tf.train.AdamOptimizer()
    train_op = optimizer.minimize(cost_op)
    
    # 初始化變數 r, fv, diff, cost_op, train_op
    session.run(tf.global_variables_initializer())
    
    # 開始尋找最低點
    for i in range(500):
        train_op.run();
    
    return r.eval()
# end-of-def



# 第二步：列出要評估的年度
nper = 1
invest = [
    #(pv, fv, hper)
    (5296, 4950, 1),
    (5296, 5224, 2),
    (5296, 5510, 3),
    (5296, 5792, 4),
    (5296, 6050, 5),
    (5296, 6290, 6),
    (5296, 7379, 10),
    (5296, 10744, 20),
    (5296, 15635, 30),
    (5296, 22743, 40),
    (5296, 33054, 50),
    (5296, 33054/2, 50),
]


# 第三步：開始運算
# 建立自己的運算環境，變數都會儲存在 session 中
session = tf.InteractiveSession()

for pv, fv, hper in invest:
   roi = eval_roi(session, pv, fv, nper, hper)
   print("第 {} 年末，解約金 {}，ROI = {}%".format(
       hper, fv, round(roi * 100,2)))
```

<br>

```
第 1 年末，解約金 4950，ROI = -6.53%
第 2 年末，解約金 5224，ROI = -0.68%
第 3 年末，解約金 5510，ROI = 1.33%
第 4 年末，解約金 5792，ROI = 2.26%
第 5 年末，解約金 6050，ROI = 2.7%
第 6 年末，解約金 6290，ROI = 2.91%
第 10 年末，解約金 7379，ROI = 3.37%
第 20 年末，解約金 10744，ROI = 3.6%
第 30 年末，解約金 15635，ROI = 3.67%
第 40 年末，解約金 22743，ROI = 3.71%
第 50 年末，解約金 33054，ROI = 3.73%
第 50 年末，解約金 16527.0，ROI = 2.3%
```

<br>
