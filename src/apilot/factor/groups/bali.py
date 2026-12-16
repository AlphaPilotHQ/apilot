"""Bali：信号特征组，源自 WorldQuant《101 Formulaic Alphas》（Kakushadze, 2015），按加密永续改造。

每个因子是人工拼出的一个完整信号，交给模型融合。注释先列论文原式，再列改造之处。公式沿用
论文的两个记号，载入时展开：``returns`` 即 ``close / delay(close, 1) - 1``；``adv{d}`` 按
论文定义是 d 根平均成交额 ``mean(close * volume, d)``。

照论文翻译：``rank`` 是截面百分位 ``pct_cs``（论文里有 ``rank - 0.5``、``1 - rank``、
``rank ^ rank``，只在 0 到 1 之间成立）；``Ts_Rank`` 是 ``rank_ts``；小数窗口向下取整；
``a ? b : c`` 写作 ``where``，比较结果当 1 / 0 用；两个表达式之间的 ``min`` / ``max``
是逐行取小 / 取大。

为加密改造：论文面对的美股单价在几美元到几百美元，加密币单价跨十几个数量级，一枚币的
价格、以币计的成交量跨币比较只反映发行量。凡是跨币比较（截面排名、``scale``、直接输出）
的量都换成无单位的对应物：
- 价差、价格变动、价格波动除以收盘价，换成收益率尺度；
- 随时间变化的价格水平换成相对自身 20 根均价，成交量换成相对自身 20 根均量；
- 论文有意按单价区分贵股、便宜股的地方（#42、#45、#47）换成成交额规模，``cap`` 同样用
  ``adv20`` 代替；美元常数按约 50 美元的典型股价换成比例（#46、#49、#51、#101）；
- 美元量与相关系数这类无单位量直接相加时（#18、#28），换成收益率后再乘 50，保住各项原来
  的相对量级，否则相加的结果只剩相关系数一项；
- 行业中性化换成全市场去均值：加密没有行业分类，币之间共同的大盘涨跌最强。去均值后只接
  线性变换和截面排名时结果不变，省去。
"""

import re

_ALPHAS = {
    # 论文：(rank(Ts_ArgMax(SignedPower(((returns < 0) ? stddev(returns, 20) : close), 2.), 5)) - 0.5)
    # 改造：收盘价换成相对 20 根均价，保留论文里价位远大于波动率的量级关系
    "alpha001": "pct_cs(idxmax(pow(where(returns < 0, std(returns, 20), close / mean(close, 20)), 2), 5)) - 0.5",
    # 论文：(-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) / open)), 6))
    "alpha002": "-1 * corr(pct_cs(delta(log(volume), 2)), pct_cs((close - open) / open), 6)",
    # 论文：(-1 * correlation(rank(open), rank(volume), 10))
    # 改造：价格、成交量换成相对自身 20 根均值
    "alpha003": "-1 * corr(pct_cs(open / mean(close, 20)), pct_cs(volume / mean(volume, 20)), 10)",
    # 论文：(-1 * Ts_Rank(rank(low), 9))
    # 改造：价格换成相对 20 根均价
    "alpha004": "-1 * rank_ts(pct_cs(low / mean(close, 20)), 9)",
    # 论文：(rank((open - (sum(vwap, 10) / 10))) * (-1 * abs(rank((close - vwap)))))
    # 改造：价差除以收盘价
    "alpha005": "pct_cs((open - mean(vwap, 10)) / close) * (-1 * abs(pct_cs((close - vwap) / close)))",
    # 论文：(-1 * correlation(open, volume, 10))
    "alpha006": "-1 * corr(open, volume, 10)",
    # 论文：((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 60)) * sign(delta(close, 7))) : (-1 * 1))
    # 改造：当根成交额与 adv20 比较（论文拿成交股数比成交额，单位不一致）
    "alpha007": "where(adv20 < close * volume, -1 * rank_ts(abs(delta(close, 7)), 60) * sign(delta(close, 7)), -1)",
    # 论文：(-1 * rank(((sum(open, 5) * sum(returns, 5)) - delay((sum(open, 5) * sum(returns, 5)), 10))))
    # 改造：除以收盘价
    "alpha008": "-1 * pct_cs((sum(open, 5) * sum(returns, 5) - delay(sum(open, 5) * sum(returns, 5), 10)) / close)",
    # 论文：((0 < ts_min(delta(close, 1), 5)) ? delta(close, 1) : ((ts_max(delta(close, 1), 5) < 0) ? delta(close, 1) : (-1 * delta(close, 1))))
    # 改造：价格变动换成收益率
    "alpha009": "where(min(returns, 5) > 0, returns, where(max(returns, 5) < 0, returns, -1 * returns))",
    # 论文：rank(((0 < ts_min(delta(close, 1), 4)) ? delta(close, 1) : ((ts_max(delta(close, 1), 4) < 0) ? delta(close, 1) : (-1 * delta(close, 1)))))
    # 改造：价格变动换成收益率
    "alpha010": "pct_cs(where(min(returns, 4) > 0, returns, where(max(returns, 4) < 0, returns, -1 * returns)))",
    # 论文：((rank(ts_max((vwap - close), 3)) + rank(ts_min((vwap - close), 3))) * rank(delta(volume, 3)))
    # 改造：价差除以收盘价，成交量变化除以 20 根均量
    "alpha011": "(pct_cs(max((vwap - close) / close, 3)) + pct_cs(min((vwap - close) / close, 3))) * pct_cs(delta(volume, 3) / mean(volume, 20))",
    # 论文：(sign(delta(volume, 1)) * (-1 * delta(close, 1)))
    # 改造：价格变动换成收益率
    "alpha012": "sign(delta(volume, 1)) * (-1 * returns)",
    # 论文：(-1 * rank(covariance(rank(close), rank(volume), 5)))
    # 改造：价格、成交量换成相对自身 20 根均值
    "alpha013": "-1 * pct_cs(cov(pct_cs(close / mean(close, 20)), pct_cs(volume / mean(volume, 20)), 5))",
    # 论文：((-1 * rank(delta(returns, 3))) * correlation(open, volume, 10))
    "alpha014": "-1 * pct_cs(delta(returns, 3)) * corr(open, volume, 10)",
    # 论文：(-1 * sum(rank(correlation(rank(high), rank(volume), 3)), 3))
    # 改造：价格、成交量换成相对自身 20 根均值
    "alpha015": "-1 * sum(pct_cs(corr(pct_cs(high / mean(close, 20)), pct_cs(volume / mean(volume, 20)), 3)), 3)",
    # 论文：(-1 * rank(covariance(rank(high), rank(volume), 5)))
    # 改造：价格、成交量换成相对自身 20 根均值
    "alpha016": "-1 * pct_cs(cov(pct_cs(high / mean(close, 20)), pct_cs(volume / mean(volume, 20)), 5))",
    # 论文：(((-1 * rank(ts_rank(close, 10))) * rank(delta(delta(close, 1), 1))) * rank(ts_rank((volume / adv20), 5)))
    # 改造：价格二阶差分除以收盘价；相对成交量用成交额
    "alpha017": "-1 * pct_cs(rank_ts(close, 10)) * pct_cs(delta(delta(close, 1), 1) / close) * pct_cs(rank_ts(close * volume / adv20, 5))",
    # 论文：(-1 * rank(((stddev(abs((close - open)), 5) + (close - open)) + correlation(close, open, 10))))
    # 改造：价格项除以收盘价再乘 50（约 50 美元的典型股价），保住它与相关系数相加时原来的量级；只除不乘时相关项会盖过价格项
    "alpha018": "-1 * pct_cs(50 * (std(abs(close - open), 5) + close - open) / close + corr(close, open, 10))",
    # 论文：((-1 * sign(((close - delay(close, 7)) + delta(close, 7)))) * (1 + rank((1 + sum(returns, 250)))))
    # 改造：论文的 (close - delay(close, 7)) + delta(close, 7) 即 2 * delta(close, 7)，符号相同
    "alpha019": "-1 * sign(delta(close, 7)) * (1 + pct_cs(1 + sum(returns, 250)))",
    # 论文：(((-1 * rank((open - delay(high, 1)))) * rank((open - delay(close, 1)))) * rank((open - delay(low, 1))))
    # 改造：跳空价差除以收盘价
    "alpha020": "-1 * pct_cs((open - delay(high, 1)) / close) * pct_cs((open - delay(close, 1)) / close) * pct_cs((open - delay(low, 1)) / close)",
    # 论文：((((sum(close, 8) / 8) + stddev(close, 8)) < (sum(close, 2) / 2)) ? (-1 * 1) : (((sum(close, 2) / 2) < ((sum(close, 8) / 8) - stddev(close, 8))) ? 1 : (((1 < (volume / adv20)) || ((volume / adv20) == 1)) ? 1 : (-1 * 1))))
    # 改造：相对成交量用成交额
    "alpha021": "where(mean(close, 8) + std(close, 8) < mean(close, 2), -1, where(mean(close, 2) < mean(close, 8) - std(close, 8), 1, where(close * volume / adv20 >= 1, 1, -1)))",
    # 论文：(-1 * (delta(correlation(high, volume, 5), 5) * rank(stddev(close, 20))))
    # 改造：价格波动除以收盘价
    "alpha022": "-1 * delta(corr(high, volume, 5), 5) * pct_cs(std(close, 20) / close)",
    # 论文：(((sum(high, 20) / 20) < high) ? (-1 * delta(high, 2)) : 0)
    # 改造：输出的价格变动除以收盘价
    "alpha023": "where(mean(high, 20) < high, -1 * delta(high, 2) / close, 0)",
    # 论文：((((delta((sum(close, 100) / 100), 100) / delay(close, 100)) < 0.05) || ((delta((sum(close, 100) / 100), 100) / delay(close, 100)) == 0.05)) ? (-1 * (close - ts_min(close, 100))) : (-1 * delta(close, 3)))
    # 改造：输出的价格变动除以收盘价
    "alpha024": "where(delta(mean(close, 100), 100) / delay(close, 100) <= 0.05, -1 * (close - min(close, 100)) / close, -1 * delta(close, 3) / close)",
    # 论文：rank(((((-1 * returns) * adv20) * vwap) * (high - close)))
    # 改造：价格项除以收盘价，保留成交额加权
    "alpha025": "pct_cs(-1 * returns * adv20 * vwap / close * (high - close) / close)",
    # 论文：(-1 * ts_max(correlation(ts_rank(volume, 5), ts_rank(high, 5), 5), 3))
    "alpha026": "-1 * max(corr(rank_ts(volume, 5), rank_ts(high, 5), 5), 3)",
    # 论文：((0.5 < rank((sum(correlation(rank(volume), rank(vwap), 6), 2) / 2.0))) ? (-1 * 1) : 1)
    # 改造：价格、成交量换成相对自身 20 根均值
    "alpha027": "where(pct_cs(mean(corr(pct_cs(volume / mean(volume, 20)), pct_cs(vwap / mean(close, 20)), 6), 2)) > 0.5, -1, 1)",
    # 论文：scale(((correlation(adv20, low, 5) + ((high + low) / 2)) - close))
    # 改造：价差除以收盘价再乘 50（约 50 美元的典型股价），保住它与相关系数相加时原来的量级
    "alpha028": "scale(corr(adv20, low, 5) + 50 * ((high + low) / 2 - close) / close)",
    # 论文：(min(product(rank(rank(scale(log(sum(ts_min(rank(rank((-1 * rank(delta((close - 1), 5))))), 2), 1))))), 1), 5) + ts_rank(delay((-1 * returns), 6), 5))
    # 改造：价格变动除以收盘价；论文里的 rank(rank(·))、sum(·, 1)、product(·, 1) 是恒等变换，省去
    "alpha029": "min(pct_cs(scale(log(min(pct_cs(-1 * pct_cs(delta(close, 5) / close)), 2)))), 5) + rank_ts(delay(-1 * returns, 6), 5)",
    # 论文：(((1.0 - rank(((sign((close - delay(close, 1))) + sign((delay(close, 1) - delay(close, 2)))) + sign((delay(close, 2) - delay(close, 3)))))) * sum(volume, 5)) / sum(volume, 20))
    "alpha030": "(1 - pct_cs(sign(delta(close, 1)) + sign(delta(delay(close, 1), 1)) + sign(delta(delay(close, 2), 1)))) * sum(volume, 5) / sum(volume, 20)",
    # 论文：((rank(rank(rank(decay_linear((-1 * rank(rank(delta(close, 10)))), 10)))) + rank((-1 * delta(close, 3)))) + sign(scale(correlation(adv20, low, 12))))
    # 改造：价格变动除以收盘价；rank(rank(·)) 与 sign(scale(·)) 化简
    "alpha031": "pct_cs(decay_linear(-1 * pct_cs(delta(close, 10) / close), 10)) + pct_cs(-1 * delta(close, 3) / close) + sign(corr(adv20, low, 12))",
    # 论文：(scale(((sum(close, 7) / 7) - close)) + (20 * scale(correlation(vwap, delay(close, 5), 230))))
    # 改造：价差除以收盘价
    "alpha032": "scale((mean(close, 7) - close) / close) + 20 * scale(corr(vwap, delay(close, 5), 230))",
    # 论文：rank((-1 * ((1 - (open / close))^1)))
    "alpha033": "pct_cs(open / close - 1)",
    # 论文：rank(((1 - rank((stddev(returns, 2) / stddev(returns, 5)))) + (1 - rank(delta(close, 1)))))
    # 改造：价格变动换成收益率
    "alpha034": "pct_cs(1 - pct_cs(std(returns, 2) / std(returns, 5)) + 1 - pct_cs(returns))",
    # 论文：((Ts_Rank(volume, 32) * (1 - Ts_Rank(((close + high) - low), 16))) * (1 - Ts_Rank(returns, 32)))
    "alpha035": "rank_ts(volume, 32) * (1 - rank_ts(close + high - low, 16)) * (1 - rank_ts(returns, 32))",
    # 论文：(((((2.21 * rank(correlation((close - open), delay(volume, 1), 15))) + (0.7 * rank((open - close)))) + (0.73 * rank(Ts_Rank(delay((-1 * returns), 6), 5)))) + rank(abs(correlation(vwap, adv20, 6)))) + (0.6 * rank((((sum(close, 200) / 200) - open) * (close - open)))))
    # 改造：价差除以收盘价
    "alpha036": "2.21 * pct_cs(corr(close - open, delay(volume, 1), 15)) + 0.7 * pct_cs((open - close) / close) + 0.73 * pct_cs(rank_ts(delay(-1 * returns, 6), 5)) + pct_cs(abs(corr(vwap, adv20, 6))) + 0.6 * pct_cs((mean(close, 200) - open) * (close - open) / pow(close, 2))",
    # 论文：(rank(correlation(delay((open - close), 1), close, 200)) + rank((open - close)))
    # 改造：价差除以收盘价
    "alpha037": "pct_cs(corr(delay(open - close, 1), close, 200)) + pct_cs((open - close) / close)",
    # 论文：((-1 * rank(Ts_Rank(close, 10))) * rank((close / open)))
    "alpha038": "-1 * pct_cs(rank_ts(close, 10)) * pct_cs(close / open)",
    # 论文：((-1 * rank((delta(close, 7) * (1 - rank(decay_linear((volume / adv20), 9)))))) * (1 + rank(sum(returns, 250))))
    # 改造：价格变动除以收盘价；相对成交量用成交额
    "alpha039": "-1 * pct_cs(delta(close, 7) / close * (1 - pct_cs(decay_linear(close * volume / adv20, 9)))) * (1 + pct_cs(sum(returns, 250)))",
    # 论文：((-1 * rank(stddev(high, 10))) * correlation(high, volume, 10))
    # 改造：价格波动除以收盘价
    "alpha040": "-1 * pct_cs(std(high, 10) / close) * corr(high, volume, 10)",
    # 论文：(((high * low)^0.5) - vwap)
    # 改造：输出的价差除以收盘价
    "alpha041": "(pow(high * low, 0.5) - vwap) / close",
    # 论文：(rank((vwap - close)) / rank((vwap + close)))
    # 改造：价差除以收盘价；论文用 rank(vwap + close) 压低高价股的权重，加密币单价由发行量决定，换成成交额规模
    "alpha042": "pct_cs((vwap - close) / close) / pct_cs(adv20)",
    # 论文：(ts_rank((volume / adv20), 20) * ts_rank((-1 * delta(close, 7)), 8))
    # 改造：相对成交量用成交额
    "alpha043": "rank_ts(close * volume / adv20, 20) * rank_ts(-1 * delta(close, 7), 8)",
    # 论文：(-1 * correlation(high, rank(volume), 5))
    # 改造：成交量换成相对 20 根均量
    "alpha044": "-1 * corr(high, pct_cs(volume / mean(volume, 20)), 5)",
    # 论文：(-1 * ((rank((sum(delay(close, 5), 20) / 20)) * correlation(close, volume, 2)) * rank(correlation(sum(close, 5), sum(close, 20), 2))))
    # 改造：滞后均价的排名换成滞后成交额规模；两根数据的相关系数只能是 ±1（两者变动方向是否相同）或无定义（一边没变动），写成 x / abs(x)：恰好 ±1，按 corr 算会带浮点误差、截面排名分不出并列；x 为 0 时按除零记空（delta(sum(close, n), 1) 即 close - delay(close, n)）
    "alpha045": "-1 * pct_cs(delay(adv20, 5)) * (delta(close, 1) * delta(volume, 1) / abs(delta(close, 1) * delta(volume, 1))) * pct_cs((close - delay(close, 5)) * (close - delay(close, 20)) / abs((close - delay(close, 5)) * (close - delay(close, 20))))",
    # 论文：((0.25 < (((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10))) ? (-1 * 1) : (((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < 0) ? 1 : ((-1 * 1) * (close - delay(close, 1)))))
    # 改造：价格斜率除以收盘价，0.25 美元的阈值按约 50 美元的典型股价换成 0.005；输出换成收益率
    "alpha046": "where(((delay(close, 20) - delay(close, 10)) / 10 - (delay(close, 10) - close) / 10) / close > 0.005, -1, where(((delay(close, 20) - delay(close, 10)) / 10 - (delay(close, 10) - close) / 10) / close < 0, 1, -1 * returns))",
    # 论文：((((rank((1 / close)) * volume) / adv20) * ((high * rank((high - close))) / (sum(high, 5) / 5))) - rank((vwap - delay(vwap, 5))))
    # 改造：论文用 rank(1 / close) 偏向低价股，换成偏向小成交额；价差除以收盘价；相对成交量用成交额
    "alpha047": "pct_cs(1 / adv20) * close * volume / adv20 * (high * pct_cs((high - close) / close) / mean(high, 5)) - pct_cs(delta(vwap, 5) / close)",
    # 论文：(indneutralize(((correlation(delta(close, 1), delta(delay(close, 1), 1), 250) * delta(close, 1)) / close), IndClass.subindustry) / sum(((delta(close, 1) / delay(close, 1))^2), 250))
    # 改造：行业中性化换成全市场去均值
    "alpha048": "(corr(delta(close, 1), delay(delta(close, 1), 1), 250) * delta(close, 1) / close - mean_cs(corr(delta(close, 1), delay(delta(close, 1), 1), 250) * delta(close, 1) / close)) / sum(pow(returns, 2), 250)",
    # 论文：(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < (-1 * 0.1)) ? 1 : ((-1 * 1) * (close - delay(close, 1))))
    # 改造：价格斜率除以收盘价，-0.1 美元的阈值换成 -0.002；输出换成收益率
    "alpha049": "where(((delay(close, 20) - delay(close, 10)) / 10 - (delay(close, 10) - close) / 10) / close < -0.002, 1, -1 * returns)",
    # 论文：(-1 * ts_max(rank(correlation(rank(volume), rank(vwap), 5)), 5))
    # 改造：价格、成交量换成相对自身 20 根均值
    "alpha050": "-1 * max(pct_cs(corr(pct_cs(volume / mean(volume, 20)), pct_cs(vwap / mean(close, 20)), 5)), 5)",
    # 论文：(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < (-1 * 0.05)) ? 1 : ((-1 * 1) * (close - delay(close, 1))))
    # 改造：价格斜率除以收盘价，-0.05 美元的阈值换成 -0.001；输出换成收益率
    "alpha051": "where(((delay(close, 20) - delay(close, 10)) / 10 - (delay(close, 10) - close) / 10) / close < -0.001, 1, -1 * returns)",
    # 论文：((((-1 * ts_min(low, 5)) + delay(ts_min(low, 5), 5)) * rank(((sum(returns, 240) - sum(returns, 20)) / 220))) * ts_rank(volume, 5))
    # 改造：价格变动除以收盘价
    "alpha052": "(delay(min(low, 5), 5) - min(low, 5)) / close * pct_cs((sum(returns, 240) - sum(returns, 20)) / 220) * rank_ts(volume, 5)",
    # 论文：(-1 * delta((((close - low) - (high - close)) / (close - low)), 9))
    "alpha053": "-1 * delta((close - low - (high - close)) / (close - low), 9)",
    # 论文：((-1 * ((low - close) * (open^5))) / ((low - high) * (close^5)))
    "alpha054": "-1 * (low - close) * pow(open, 5) / ((low - high) * pow(close, 5))",
    # 论文：(-1 * correlation(rank(((close - ts_min(low, 12)) / (ts_max(high, 12) - ts_min(low, 12)))), rank(volume), 6))
    # 改造：成交量换成相对 20 根均量
    "alpha055": "-1 * corr(pct_cs((close - min(low, 12)) / (max(high, 12) - min(low, 12))), pct_cs(volume / mean(volume, 20)), 6)",
    # 论文：(0 - (1 * (rank((sum(returns, 10) / sum(sum(returns, 2), 3))) * rank((returns * cap)))))
    # 改造：没有市值数据，cap 换成成交额规模 adv20
    "alpha056": "-1 * pct_cs(sum(returns, 10) / sum(sum(returns, 2), 3)) * pct_cs(returns * adv20)",
    # 论文：(0 - (1 * ((close - vwap) / decay_linear(rank(ts_argmax(close, 30)), 2))))
    # 改造：价差除以收盘价
    "alpha057": "-1 * (close - vwap) / close / decay_linear(pct_cs(idxmax(close, 30)), 2)",
    # 论文：(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, IndClass.sector), volume, 3.92795), 7.89291), 5.50322))
    # 改造：价格换成相对 20 根均价后全市场去均值，代替行业中性化
    "alpha058": "-1 * rank_ts(decay_linear(corr(vwap / mean(close, 20) - mean_cs(vwap / mean(close, 20)), volume, 3), 7), 5)",
    # 论文：(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(((vwap * 0.728317) + (vwap * (1 - 0.728317))), IndClass.industry), volume, 4.25197), 16.2289), 8.19648))
    # 改造：论文的 vwap * w + vwap * (1 - w) 即 vwap；价格换成相对 20 根均价后全市场去均值
    "alpha059": "-1 * rank_ts(decay_linear(corr(vwap / mean(close, 20) - mean_cs(vwap / mean(close, 20)), volume, 4), 16), 8)",
    # 论文：(0 - (1 * ((2 * scale(rank(((((close - low) - (high - close)) / (high - low)) * volume)))) - scale(rank(ts_argmax(close, 10))))))
    # 改造：成交量换成相对 20 根均量
    "alpha060": "-1 * (2 * scale(pct_cs((close - low - (high - close)) / (high - low) * volume / mean(volume, 20))) - scale(pct_cs(idxmax(close, 10))))",
    # 论文：(rank((vwap - ts_min(vwap, 16.1219))) < rank(correlation(vwap, adv180, 17.9282)))
    # 改造：价差除以收盘价
    "alpha061": "pct_cs((vwap - min(vwap, 16)) / close) < pct_cs(corr(vwap, adv180, 17))",
    # 论文：((rank(correlation(vwap, sum(adv20, 22.4101), 9.91009)) < rank(((rank(open) + rank(open)) < (rank(((high + low) / 2)) + rank(high))))) * -1)
    # 改造：同一根 K 线几个价格的排名相互比较，换成各自相对收盘价
    "alpha062": "(pct_cs(corr(vwap, sum(adv20, 22), 9)) < pct_cs(2 * pct_cs(open / close) < pct_cs((high + low) / 2 / close) + pct_cs(high / close))) * -1",
    # 论文：((rank(decay_linear(delta(IndNeutralize(close, IndClass.industry), 2.25164), 8.22237)) - rank(decay_linear(correlation(((vwap * 0.318108) + (open * (1 - 0.318108))), sum(adv180, 37.2467), 13.557), 12.2883))) * -1)
    # 改造：价格变动除以收盘价；去均值后只接线性变换和截面排名，不影响结果，省去中性化
    "alpha063": "(pct_cs(decay_linear(delta(close, 2) / close, 8)) - pct_cs(decay_linear(corr(vwap * 0.318108 + open * 0.681892, sum(adv180, 37), 13), 12))) * -1",
    # 论文：((rank(correlation(sum(((open * 0.178404) + (low * (1 - 0.178404))), 12.7054), sum(adv120, 12.7054), 16.6208)) < rank(delta(((((high + low) / 2) * 0.178404) + (vwap * (1 - 0.178404))), 3.69741))) * -1)
    # 改造：价格变动除以收盘价
    "alpha064": "(pct_cs(corr(sum(open * 0.178404 + low * 0.821596, 12), sum(adv120, 12), 16)) < pct_cs(delta((high + low) / 2 * 0.178404 + vwap * 0.821596, 3) / close)) * -1",
    # 论文：((rank(correlation(((open * 0.00817205) + (vwap * (1 - 0.00817205))), sum(adv60, 8.6911), 6.40374)) < rank((open - ts_min(open, 13.635)))) * -1)
    # 改造：价差除以收盘价
    "alpha065": "(pct_cs(corr(open * 0.00817205 + vwap * 0.99182795, sum(adv60, 8), 6)) < pct_cs((open - min(open, 13)) / close)) * -1",
    # 论文：((rank(decay_linear(delta(vwap, 3.51013), 7.23052)) + Ts_Rank(decay_linear(((((low * 0.96633) + (low * (1 - 0.96633))) - vwap) / (open - ((high + low) / 2))), 11.4157), 6.72611)) * -1)
    # 改造：价格变动除以收盘价；论文的 low * w + low * (1 - w) 即 low
    "alpha066": "(pct_cs(decay_linear(delta(vwap, 3) / close, 7)) + rank_ts(decay_linear((low - vwap) / (open - (high + low) / 2), 11), 6)) * -1",
    # 论文：((rank((high - ts_min(high, 2.14593)))^rank(correlation(IndNeutralize(vwap, IndClass.sector), IndNeutralize(adv20, IndClass.subindustry), 6.02936))) * -1)
    # 改造：价差除以收盘价；价格换成相对 20 根均价；行业中性化换成全市场去均值
    "alpha067": "pow(pct_cs((high - min(high, 2)) / close), pct_cs(corr(vwap / mean(close, 20) - mean_cs(vwap / mean(close, 20)), adv20 - mean_cs(adv20), 6))) * -1",
    # 论文：((Ts_Rank(correlation(rank(high), rank(adv15), 8.91644), 13.9333) < rank(delta(((close * 0.518371) + (low * (1 - 0.518371))), 1.06157))) * -1)
    # 改造：价格换成相对 20 根均价；价格变动除以收盘价
    "alpha068": "(rank_ts(corr(pct_cs(high / mean(close, 20)), pct_cs(adv15), 8), 13) < pct_cs(delta(close * 0.518371 + low * 0.481629, 1) / close)) * -1",
    # 论文：((rank(ts_max(delta(IndNeutralize(vwap, IndClass.industry), 2.72412), 4.79344))^Ts_Rank(correlation(((close * 0.490655) + (vwap * (1 - 0.490655))), adv20, 4.92416), 9.0615)) * -1)
    # 改造：价格变动除以收盘价后全市场去均值，代替行业中性化
    "alpha069": "pow(pct_cs(max(delta(vwap, 2) / close - mean_cs(delta(vwap, 2) / close), 4)), rank_ts(corr(close * 0.490655 + vwap * 0.509345, adv20, 4), 9)) * -1",
    # 论文：((rank(delta(vwap, 1.29456))^Ts_Rank(correlation(IndNeutralize(close, IndClass.industry), adv50, 17.8256), 17.9171)) * -1)
    # 改造：价格变动除以收盘价；价格换成相对 20 根均价后全市场去均值
    "alpha070": "pow(pct_cs(delta(vwap, 1) / close), rank_ts(corr(close / mean(close, 20) - mean_cs(close / mean(close, 20)), adv50, 17), 17)) * -1",
    # 论文：max(Ts_Rank(decay_linear(correlation(Ts_Rank(close, 3.43976), Ts_Rank(adv180, 12.0647), 18.0175), 4.20501), 15.6948), Ts_Rank(decay_linear((rank(((low + open) - (vwap + vwap)))^2), 16.4662), 4.4388))
    # 改造：价差除以收盘价
    "alpha071": "maximum(rank_ts(decay_linear(corr(rank_ts(close, 3), rank_ts(adv180, 12), 18), 4), 15), rank_ts(decay_linear(pow(pct_cs((low + open - 2 * vwap) / close), 2), 16), 4))",
    # 论文：(rank(decay_linear(correlation(((high + low) / 2), adv40, 8.93345), 10.1519)) / rank(decay_linear(correlation(Ts_Rank(vwap, 3.72469), Ts_Rank(volume, 18.5188), 6.86671), 2.95011)))
    "alpha072": "pct_cs(decay_linear(corr((high + low) / 2, adv40, 8), 10)) / pct_cs(decay_linear(corr(rank_ts(vwap, 3), rank_ts(volume, 18), 6), 2))",
    # 论文：(max(rank(decay_linear(delta(vwap, 4.72775), 2.91864)), Ts_Rank(decay_linear(((delta(((open * 0.147155) + (low * (1 - 0.147155))), 2.03608) / ((open * 0.147155) + (low * (1 - 0.147155)))) * -1), 3.33829), 16.7411)) * -1)
    # 改造：价格变动除以收盘价
    "alpha073": "maximum(pct_cs(decay_linear(delta(vwap, 4) / close, 2)), rank_ts(decay_linear(-1 * delta(open * 0.147155 + low * 0.852845, 2) / (open * 0.147155 + low * 0.852845), 3), 16)) * -1",
    # 论文：((rank(correlation(close, sum(adv30, 37.4843), 15.1365)) < rank(correlation(rank(((high * 0.0261661) + (vwap * (1 - 0.0261661)))), rank(volume), 11.4791))) * -1)
    # 改造：价格、成交量换成相对自身 20 根均值
    "alpha074": "(pct_cs(corr(close, sum(adv30, 37), 15)) < pct_cs(corr(pct_cs((high * 0.0261661 + vwap * 0.9738339) / mean(close, 20)), pct_cs(volume / mean(volume, 20)), 11))) * -1",
    # 论文：(rank(correlation(vwap, volume, 4.24304)) < rank(correlation(rank(low), rank(adv50), 12.4413)))
    # 改造：价格换成相对 20 根均价
    "alpha075": "pct_cs(corr(vwap, volume, 4)) < pct_cs(corr(pct_cs(low / mean(close, 20)), pct_cs(adv50), 12))",
    # 论文：(max(rank(decay_linear(delta(vwap, 1.24383), 11.8259)), Ts_Rank(decay_linear(Ts_Rank(correlation(IndNeutralize(low, IndClass.sector), adv81, 8.14941), 19.569), 17.1543), 19.383)) * -1)
    # 改造：价格变动除以收盘价；价格换成相对 20 根均价后全市场去均值
    "alpha076": "maximum(pct_cs(decay_linear(delta(vwap, 1) / close, 11)), rank_ts(decay_linear(rank_ts(corr(low / mean(close, 20) - mean_cs(low / mean(close, 20)), adv81, 8), 19), 17), 19)) * -1",
    # 论文：min(rank(decay_linear(((((high + low) / 2) + high) - (vwap + high)), 20.0451)), rank(decay_linear(correlation(((high + low) / 2), adv40, 3.1614), 5.64125)))
    # 改造：论文的 ((high + low) / 2 + high) - (vwap + high) 即 (high + low) / 2 - vwap，除以收盘价
    "alpha077": "minimum(pct_cs(decay_linear(((high + low) / 2 - vwap) / close, 20)), pct_cs(decay_linear(corr((high + low) / 2, adv40, 3), 5)))",
    # 论文：(rank(correlation(sum(((low * 0.352233) + (vwap * (1 - 0.352233))), 19.7428), sum(adv40, 19.7428), 6.83313))^rank(correlation(rank(vwap), rank(volume), 5.77492)))
    # 改造：价格、成交量换成相对自身 20 根均值
    "alpha078": "pow(pct_cs(corr(sum(low * 0.352233 + vwap * 0.647767, 19), sum(adv40, 19), 6)), pct_cs(corr(pct_cs(vwap / mean(close, 20)), pct_cs(volume / mean(volume, 20)), 5)))",
    # 论文：(rank(delta(IndNeutralize(((close * 0.60733) + (open * (1 - 0.60733))), IndClass.sector), 1.23438)) < rank(correlation(Ts_Rank(vwap, 3.60973), Ts_Rank(adv150, 9.18637), 14.6644)))
    # 改造：价格变动除以收盘价；去均值后直接截面排名，不影响结果，省去中性化
    "alpha079": "pct_cs(delta(close * 0.60733 + open * 0.39267, 1) / close) < pct_cs(corr(rank_ts(vwap, 3), rank_ts(adv150, 9), 14))",
    # 论文：((rank(Sign(delta(IndNeutralize(((open * 0.868128) + (high * (1 - 0.868128))), IndClass.industry), 4.04545)))^Ts_Rank(correlation(high, adv10, 5.11456), 5.53756)) * -1)
    # 改造：价格变动除以收盘价后全市场去均值，代替行业中性化
    "alpha080": "pow(pct_cs(sign(delta(open * 0.868128 + high * 0.131872, 4) / close - mean_cs(delta(open * 0.868128 + high * 0.131872, 4) / close))), rank_ts(corr(high, adv10, 5), 5)) * -1",
    # 论文：((rank(Log(product(rank((rank(correlation(vwap, sum(adv10, 49.6054), 8.47743))^4)), 14.9655))) < rank(correlation(rank(vwap), rank(volume), 5.07914))) * -1)
    # 改造：价格、成交量换成相对自身 20 根均值
    "alpha081": "(pct_cs(log(product(pct_cs(pow(pct_cs(corr(vwap, sum(adv10, 49), 8)), 4)), 14))) < pct_cs(corr(pct_cs(vwap / mean(close, 20)), pct_cs(volume / mean(volume, 20)), 5))) * -1",
    # 论文：(min(rank(decay_linear(delta(open, 1.46063), 14.8717)), Ts_Rank(decay_linear(correlation(IndNeutralize(volume, IndClass.sector), ((open * 0.634196) + (open * (1 - 0.634196))), 17.4842), 6.92131), 13.4283)) * -1)
    # 改造：价格变动除以收盘价；成交量换成相对 20 根均量后全市场去均值；论文的 open * w + open * (1 - w) 即 open
    "alpha082": "minimum(pct_cs(decay_linear(delta(open, 1) / close, 14)), rank_ts(decay_linear(corr(volume / mean(volume, 20) - mean_cs(volume / mean(volume, 20)), open, 17), 6), 13)) * -1",
    # 论文：((rank(delay(((high - low) / (sum(close, 5) / 5)), 2)) * rank(rank(volume))) / (((high - low) / (sum(close, 5) / 5)) / (vwap - close)))
    # 改造：成交量换成相对 20 根均量；价差除以收盘价；rank(rank(·)) 化简
    "alpha083": "pct_cs(delay((high - low) / mean(close, 5), 2)) * pct_cs(volume / mean(volume, 20)) / ((high - low) / mean(close, 5) / ((vwap - close) / close))",
    # 论文：SignedPower(Ts_Rank((vwap - ts_max(vwap, 15.3217)), 20.7127), delta(close, 4.96796))
    # 改造：指数里的价格变动除以收盘价
    "alpha084": "pow(rank_ts(vwap - max(vwap, 15), 20), delta(close, 4) / close)",
    # 论文：(rank(correlation(((high * 0.876703) + (close * (1 - 0.876703))), adv30, 9.61331))^rank(correlation(Ts_Rank(((high + low) / 2), 3.70596), Ts_Rank(volume, 10.1595), 7.11408)))
    "alpha085": "pow(pct_cs(corr(high * 0.876703 + close * 0.123297, adv30, 9)), pct_cs(corr(rank_ts((high + low) / 2, 3), rank_ts(volume, 10), 7)))",
    # 论文：((Ts_Rank(correlation(close, sum(adv20, 14.7444), 6.00049), 20.4195) < rank(((open + close) - (vwap + open)))) * -1)
    # 改造：论文的 (open + close) - (vwap + open) 即 close - vwap，除以收盘价
    "alpha086": "(rank_ts(corr(close, sum(adv20, 14), 6), 20) < pct_cs((close - vwap) / close)) * -1",
    # 论文：(max(rank(decay_linear(delta(((close * 0.369701) + (vwap * (1 - 0.369701))), 1.91233), 2.65461)), Ts_Rank(decay_linear(abs(correlation(IndNeutralize(adv81, IndClass.industry), close, 13.4132)), 4.89768), 14.4535)) * -1)
    # 改造：价格变动除以收盘价；行业中性化换成全市场去均值
    "alpha087": "maximum(pct_cs(decay_linear(delta(close * 0.369701 + vwap * 0.630299, 1) / close, 2)), rank_ts(decay_linear(abs(corr(adv81 - mean_cs(adv81), close, 13)), 4), 14)) * -1",
    # 论文：min(rank(decay_linear(((rank(open) + rank(low)) - (rank(high) + rank(close))), 8.06882)), Ts_Rank(decay_linear(correlation(Ts_Rank(close, 8.44728), Ts_Rank(adv60, 20.6966), 8.01266), 6.65053), 2.61957))
    # 改造：同一根 K 线几个价格的排名相互比较，换成各自相对收盘价（rank(close) 相对自身恒为常数，省去）
    "alpha088": "minimum(pct_cs(decay_linear(pct_cs(open / close) + pct_cs(low / close) - pct_cs(high / close), 8)), rank_ts(decay_linear(corr(rank_ts(close, 8), rank_ts(adv60, 20), 8), 6), 2))",
    # 论文：(Ts_Rank(decay_linear(correlation(((low * 0.967285) + (low * (1 - 0.967285))), adv10, 6.94279), 5.51607), 3.79744) - Ts_Rank(decay_linear(delta(IndNeutralize(vwap, IndClass.industry), 3.48158), 10.1466), 15.3012))
    # 改造：论文的 low * w + low * (1 - w) 即 low；价格变动除以收盘价后全市场去均值
    "alpha089": "rank_ts(decay_linear(corr(low, adv10, 6), 5), 3) - rank_ts(decay_linear(delta(vwap, 3) / close - mean_cs(delta(vwap, 3) / close), 10), 15)",
    # 论文：((rank((close - ts_max(close, 4.66719)))^Ts_Rank(correlation(IndNeutralize(adv40, IndClass.subindustry), low, 5.38375), 3.21856)) * -1)
    # 改造：价差除以收盘价；行业中性化换成全市场去均值
    "alpha090": "pow(pct_cs((close - max(close, 4)) / close), rank_ts(corr(adv40 - mean_cs(adv40), low, 5), 3)) * -1",
    # 论文：((Ts_Rank(decay_linear(decay_linear(correlation(IndNeutralize(close, IndClass.industry), volume, 9.74928), 16.398), 3.83219), 4.8667) - rank(decay_linear(correlation(vwap, adv30, 4.01303), 2.6809))) * -1)
    # 改造：价格换成相对 20 根均价后全市场去均值
    "alpha091": "(rank_ts(decay_linear(decay_linear(corr(close / mean(close, 20) - mean_cs(close / mean(close, 20)), volume, 9), 16), 3), 4) - pct_cs(decay_linear(corr(vwap, adv30, 4), 2))) * -1",
    # 论文：min(Ts_Rank(decay_linear(((((high + low) / 2) + close) < (low + open)), 14.7221), 18.8683), Ts_Rank(decay_linear(correlation(rank(low), rank(adv30), 7.58555), 6.94024), 6.80584))
    # 改造：价格换成相对 20 根均价
    "alpha092": "minimum(rank_ts(decay_linear((high + low) / 2 + close < low + open, 14), 18), rank_ts(decay_linear(corr(pct_cs(low / mean(close, 20)), pct_cs(adv30), 7), 6), 6))",
    # 论文：(Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, IndClass.industry), adv81, 17.4193), 19.848), 7.54455) / rank(decay_linear(delta(((close * 0.524434) + (vwap * (1 - 0.524434))), 2.77377), 16.2664)))
    # 改造：价格换成相对 20 根均价后全市场去均值；价格变动除以收盘价
    "alpha093": "rank_ts(decay_linear(corr(vwap / mean(close, 20) - mean_cs(vwap / mean(close, 20)), adv81, 17), 19), 7) / pct_cs(decay_linear(delta(close * 0.524434 + vwap * 0.475566, 2) / close, 16))",
    # 论文：((rank((vwap - ts_min(vwap, 11.5783)))^Ts_Rank(correlation(Ts_Rank(vwap, 19.6462), Ts_Rank(adv60, 4.02992), 18.0926), 2.70756)) * -1)
    # 改造：价差除以收盘价
    "alpha094": "pow(pct_cs((vwap - min(vwap, 11)) / close), rank_ts(corr(rank_ts(vwap, 19), rank_ts(adv60, 4), 18), 2)) * -1",
    # 论文：(rank((open - ts_min(open, 12.4105))) < Ts_Rank((rank(correlation(sum(((high + low) / 2), 19.1351), sum(adv40, 19.1351), 12.8742))^5), 11.7584))
    # 改造：价差除以收盘价
    "alpha095": "pct_cs((open - min(open, 12)) / close) < rank_ts(pow(pct_cs(corr(sum((high + low) / 2, 19), sum(adv40, 19), 12)), 5), 11)",
    # 论文：(max(Ts_Rank(decay_linear(correlation(rank(vwap), rank(volume), 3.83878), 4.16783), 8.38151), Ts_Rank(decay_linear(Ts_ArgMax(correlation(Ts_Rank(close, 7.45404), Ts_Rank(adv60, 4.13242), 3.65459), 12.6556), 14.0365), 13.4143)) * -1)
    # 改造：价格、成交量换成相对自身 20 根均值
    "alpha096": "maximum(rank_ts(decay_linear(corr(pct_cs(vwap / mean(close, 20)), pct_cs(volume / mean(volume, 20)), 3), 4), 8), rank_ts(decay_linear(idxmax(corr(rank_ts(close, 7), rank_ts(adv60, 4), 3), 12), 14), 13)) * -1",
    # 论文：((rank(decay_linear(delta(IndNeutralize(((low * 0.721001) + (vwap * (1 - 0.721001))), IndClass.industry), 3.3705), 20.4523)) - Ts_Rank(decay_linear(Ts_Rank(correlation(Ts_Rank(low, 7.87871), Ts_Rank(adv60, 17.255), 4.97547), 18.5925), 15.7152), 6.71659)) * -1)
    # 改造：价格变动除以收盘价；去均值后只接线性变换和截面排名，不影响结果，省去中性化
    "alpha097": "(pct_cs(decay_linear(delta(low * 0.721001 + vwap * 0.278999, 3) / close, 20)) - rank_ts(decay_linear(rank_ts(corr(rank_ts(low, 7), rank_ts(adv60, 17), 4), 18), 15), 6)) * -1",
    # 论文：(rank(decay_linear(correlation(vwap, sum(adv5, 26.4719), 4.58418), 7.18088)) - rank(decay_linear(Ts_Rank(Ts_ArgMin(correlation(rank(open), rank(adv15), 20.8187), 8.62571), 6.95668), 8.07206)))
    # 改造：价格换成相对 20 根均价
    "alpha098": "pct_cs(decay_linear(corr(vwap, sum(adv5, 26), 4), 7)) - pct_cs(decay_linear(rank_ts(idxmin(corr(pct_cs(open / mean(close, 20)), pct_cs(adv15), 20), 8), 6), 8))",
    # 论文：((rank(correlation(sum(((high + low) / 2), 19.8975), sum(adv60, 19.8975), 8.8136)) < rank(correlation(low, volume, 6.28259))) * -1)
    "alpha099": "(pct_cs(corr(sum((high + low) / 2, 19), sum(adv60, 19), 8)) < pct_cs(corr(low, volume, 6))) * -1",
    # 论文：(0 - (1 * (((1.5 * scale(indneutralize(indneutralize(rank(((((close - low) - (high - close)) / (high - low)) * volume)), IndClass.subindustry), IndClass.subindustry))) - scale(indneutralize((correlation(close, rank(adv20), 5) - rank(ts_argmin(close, 30))), IndClass.subindustry))) * (volume / adv20))))
    # 改造：成交量换成相对 20 根均量；行业中性化换成全市场去均值（论文连做两次，结果相同）；相对成交量用成交额
    "alpha100": "-1 * (1.5 * scale(pct_cs((close - low - (high - close)) / (high - low) * volume / mean(volume, 20)) - mean_cs(pct_cs((close - low - (high - close)) / (high - low) * volume / mean(volume, 20)))) - scale(corr(close, pct_cs(adv20), 5) - pct_cs(idxmin(close, 30)) - mean_cs(corr(close, pct_cs(adv20), 5) - pct_cs(idxmin(close, 30))))) * (close * volume / adv20)",
    # 论文：((close - open) / ((high - low) + .001))
    # 改造：0.001 美元的防零项按约 50 美元的典型股价换成收盘价的 0.00002
    "alpha101": "(close - open) / (high - low + 0.00002 * close)",
}

_MACROS = (
    (re.compile(r"\breturns\b"), "(close / delay(close, 1) - 1)"),
    (re.compile(r"\badv(\d+)\b"), r"mean(close * volume, \1)"),
)


def _expand(formula: str) -> str:
    for pattern, replacement in _MACROS:
        formula = pattern.sub(replacement, formula)
    return formula


BALI: dict[str, str] = {name: _expand(f) for name, f in _ALPHAS.items()}
