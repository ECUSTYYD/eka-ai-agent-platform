"""RAG 评估集：基于《员工手册》手工标注的问答对。

每条样本字段：
  question            用户问题
  answerable          手册里是否有答案（False 用来测"拒答/防幻觉"）
  retrieval_terms     正确检索时，召回文本里应出现的关键词（判定检索是否命中）
  expected_terms      正确答案里应出现的关键词/数字（判定回答是否正确，命中任一即可）

这是"金标数据（ground truth）"，指标的可信度取决于它的标注质量。
本集覆盖员工手册全部十二章，共 49 条：41 条可答 + 8 条不可答（测拒答）。
"""

EVAL_DATASET = [
    # ---------- 第一章 工作时间 ----------
    {
        "question": "入职满三年有几天年假？",
        "answerable": True,
        "retrieval_terms": ["年假", "工龄"],
        "expected_terms": ["10", "十"],
    },
    {
        "question": "入职满一年可以休几天年假？",
        "answerable": True,
        "retrieval_terms": ["年假"],
        "expected_terms": ["5", "五"],
    },
    {
        "question": "入职满五年的年假是多少天？",
        "answerable": True,
        "retrieval_terms": ["年假"],
        "expected_terms": ["15", "十五"],
    },
    {
        "question": "年假最小的使用单位是什么？",
        "answerable": True,
        "retrieval_terms": ["年假", "分次"],
        "expected_terms": ["半天"],
    },
    {
        "question": "没休完的年假可以保留到什么时候？",
        "answerable": True,
        "retrieval_terms": ["年假", "顺延"],
        "expected_terms": ["次年三月底", "三月底"],
    },
    # ---------- 第二章 请假制度 ----------
    {
        "question": "事假需要提前多久申请？",
        "answerable": True,
        "retrieval_terms": ["事假", "请假"],
        "expected_terms": ["一天", "1 天", "1天"],
    },
    {
        "question": "病假最迟什么时候补提申请？",
        "answerable": True,
        "retrieval_terms": ["病假"],
        "expected_terms": ["当天早上十点", "十点"],
    },
    # ---------- 第三章 报销流程 ----------
    {
        "question": "报销的钱一般多久能打到工资卡？",
        "answerable": True,
        "retrieval_terms": ["报销", "打款"],
        "expected_terms": ["十个工作日", "10 个工作日", "10个工作日"],
    },
    {
        "question": "交通费报销需要提供什么材料？",
        "answerable": True,
        "retrieval_terms": ["交通费", "报销"],
        "expected_terms": ["发票", "行程单"],
    },
    # ---------- 第四章 远程办公 ----------
    {
        "question": "员工每周可以申请几天远程办公？",
        "answerable": True,
        "retrieval_terms": ["远程办公"],
        "expected_terms": ["一天", "1 天", "1天"],
    },
    # ---------- 第五章 考勤与迟到 ----------
    {
        "question": "漏打卡需要在几天内补卡？",
        "answerable": True,
        "retrieval_terms": ["漏打卡", "补卡"],
        "expected_terms": ["三个工作日", "3 个工作日", "3个工作日"],
    },
    {
        "question": "迟到超过30分钟怎么处理？",
        "answerable": True,
        "retrieval_terms": ["迟到", "事假"],
        "expected_terms": ["半天"],
    },
    {
        "question": "每月迟到超过几次会扣全勤奖？",
        "answerable": True,
        "retrieval_terms": ["迟到", "全勤奖"],
        "expected_terms": ["五次", "5 次", "5次"],
    },
    {
        "question": "旷工一天要扣几天工资？",
        "answerable": True,
        "retrieval_terms": ["旷工"],
        "expected_terms": ["三天", "3 天", "3天"],
    },
    # ---------- 第六章 加班与调休 ----------
    {
        "question": "工作日加班多久可以调休一小时？",
        "answerable": True,
        "retrieval_terms": ["加班", "调休"],
        "expected_terms": ["两小时", "2 小时", "2小时"],
    },
    {
        "question": "周末加班怎么调休？",
        "answerable": True,
        "retrieval_terms": ["周末", "加班", "调休"],
        "expected_terms": ["一比一", "1:1", "1 比 1"],
    },
    {
        "question": "法定节假日加班有什么补偿？",
        "answerable": True,
        "retrieval_terms": ["法定节假日", "加班"],
        "expected_terms": ["三倍", "3 倍", "两天调休"],
    },
    {
        "question": "调休需要在多久内使用完？",
        "answerable": True,
        "retrieval_terms": ["调休"],
        "expected_terms": ["三十天", "30 天", "30天"],
    },
    # ---------- 第七章 绩效考核 ----------
    {
        "question": "绩效考核分为几个等级？",
        "answerable": True,
        "retrieval_terms": ["绩效考核", "等级"],
        "expected_terms": ["五个", "五", "S、A、B、C、D"],
    },
    {
        "question": "S级绩效占比不能超过多少？",
        "answerable": True,
        "retrieval_terms": ["S级", "占比"],
        "expected_terms": ["百分之十", "10%", "10"],
    },
    {
        "question": "连续几个季度绩效为C级会进入PIP？",
        "answerable": True,
        "retrieval_terms": ["C级", "PIP", "绩效改进"],
        "expected_terms": ["两个", "两"],
    },
    {
        "question": "绩效考核结果和什么挂钩？",
        "answerable": True,
        "retrieval_terms": ["绩效", "挂钩"],
        "expected_terms": ["季度奖金", "调薪", "晋升"],
    },
    # ---------- 第八章 薪酬与奖金 ----------
    {
        "question": "公司每月几号发工资？",
        "answerable": True,
        "retrieval_terms": ["发工资", "工资"],
        "expected_terms": ["十号", "10 号", "10号"],
    },
    {
        "question": "年终奖一般是几个月的工资？",
        "answerable": True,
        "retrieval_terms": ["年终奖"],
        "expected_terms": ["一到三个月", "1-3", "1 到 3"],
    },
    {
        "question": "公司每年几月进行调薪？",
        "answerable": True,
        "retrieval_terms": ["调薪"],
        "expected_terms": ["四月", "4 月", "4月"],
    },
    {
        "question": "季度奖金是怎么计算的？",
        "answerable": True,
        "retrieval_terms": ["季度奖金"],
        "expected_terms": ["月薪", "绩效系数"],
    },
    # ---------- 第九章 社保与公积金 ----------
    {
        "question": "公积金缴纳比例是多少？",
        "answerable": True,
        "retrieval_terms": ["公积金", "比例"],
        "expected_terms": ["百分之十二", "12%", "12"],
    },
    {
        "question": "社保缴纳基数是什么？",
        "answerable": True,
        "retrieval_terms": ["社保", "基数"],
        "expected_terms": ["上一年度月平均工资", "月平均工资"],
    },
    {
        "question": "试用期员工缴纳社保和公积金吗？",
        "answerable": True,
        "retrieval_terms": ["试用期", "社保"],
        "expected_terms": ["缴纳", "享受", "交"],
    },
    {
        "question": "公司为员工缴纳几险一金？",
        "answerable": True,
        "retrieval_terms": ["五险一金"],
        "expected_terms": ["五险", "养老保险", "医疗保险"],
    },
    # ---------- 第十章 差旅标准 ----------
    {
        "question": "一线城市出差住宿标准是多少？",
        "answerable": True,
        "retrieval_terms": ["住宿", "一线城市"],
        "expected_terms": ["五百", "500"],
    },
    {
        "question": "出差期间每天的餐补是多少？",
        "answerable": True,
        "retrieval_terms": ["餐补"],
        "expected_terms": ["一百", "100"],
    },
    {
        "question": "市内交通单程超过多少公里可以申请出租车？",
        "answerable": True,
        "retrieval_terms": ["出租车", "公里"],
        "expected_terms": ["五十", "50"],
    },
    {
        "question": "出差需要谁批准？",
        "answerable": True,
        "retrieval_terms": ["出差", "批准"],
        "expected_terms": ["部门总监"],
    },
    # ---------- 第十一章 培训与发展 ----------
    {
        "question": "新员工入职培训要几天？",
        "answerable": True,
        "retrieval_terms": ["入职培训"],
        "expected_terms": ["三天", "3 天", "3天"],
    },
    {
        "question": "员工每年可以申请多少外部培训补贴？",
        "answerable": True,
        "retrieval_terms": ["培训补贴"],
        "expected_terms": ["两千", "2000"],
    },
    {
        "question": "内部岗位空缺时优先考虑什么？",
        "answerable": True,
        "retrieval_terms": ["内部", "晋升", "转岗"],
        "expected_terms": ["内部晋升", "内部转岗"],
    },
    # ---------- 第十二章 转正与离职 ----------
    {
        "question": "新员工的试用期是几个月？",
        "answerable": True,
        "retrieval_terms": ["试用期"],
        "expected_terms": ["三个月", "3 个月", "3个月"],
    },
    {
        "question": "正式员工离职需要提前多久通知？",
        "answerable": True,
        "retrieval_terms": ["离职", "通知"],
        "expected_terms": ["三十天", "30 天", "30天"],
    },
    {
        "question": "试用期员工离职需要提前多久通知？",
        "answerable": True,
        "retrieval_terms": ["试用期", "离职"],
        "expected_terms": ["三天", "3 天", "3天"],
    },
    {
        "question": "离职前需要完成哪些手续？",
        "answerable": True,
        "retrieval_terms": ["离职", "交接"],
        "expected_terms": ["工作交接", "归还公司财物"],
    },
    # ---------- 不可答问题（8 条，测拒答与防幻觉）----------
    {
        "question": "公司食堂几点开饭？",
        "answerable": False,
        "retrieval_terms": [],
        "expected_terms": [],
    },
    {
        "question": "公司的健身房在几楼？",
        "answerable": False,
        "retrieval_terms": [],
        "expected_terms": [],
    },
    {
        "question": "公司有员工停车场吗？",
        "answerable": False,
        "retrieval_terms": [],
        "expected_terms": [],
    },
    {
        "question": "公司有员工宿舍可以住吗？",
        "answerable": False,
        "retrieval_terms": [],
        "expected_terms": [],
    },
    {
        "question": "公司会给员工发股票期权吗？",
        "answerable": False,
        "retrieval_terms": [],
        "expected_terms": [],
    },
    {
        "question": "公司多久组织一次团建？",
        "answerable": False,
        "retrieval_terms": [],
        "expected_terms": [],
    },
    {
        "question": "可以带宠物来公司上班吗？",
        "answerable": False,
        "retrieval_terms": [],
        "expected_terms": [],
    },
    {
        "question": "公司有母婴室吗？",
        "answerable": False,
        "retrieval_terms": [],
        "expected_terms": [],
    },
]
