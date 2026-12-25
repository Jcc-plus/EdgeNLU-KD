"""Deterministic, self-authored edge-assistant examples and synthetic ASR noise."""

from __future__ import annotations

import hashlib
import itertools
import re
from collections.abc import Iterable
from typing import Any

VERSION = "edge_synthetic_v1"

NORMAL_VALUES: dict[str, dict[str, tuple[str, ...]]] = {
    "set_alarm": {"time": ("7点", "8点", "早上6点30分", "晚上10点", "9点15分")},
    "set_timer": {"duration": ("5分钟", "10分钟", "半小时", "1小时", "1小时30分钟")},
    "set_ac": {
        "room": ("客厅", "卧室", "书房", "主卧", "儿童房", "会议室"),
        "temperature": (
            "18度",
            "20度",
            "21度",
            "22度",
            "23度",
            "24度",
            "二十五度",
            "26度",
            "27度",
            "22.5度",
        ),
    },
    "navigate": {"destination": ("人民广场", "北京南站", "公司", "学校", "最近的地铁站")},
    "play_music": {"song": ("稻香", "七里香", "晴天", "夜曲")},
    "send_message": {
        "contact": ("妈妈", "爸爸", "小王", "张三", "李四", "王五", "项目群", "家人群"),
        "content": (
            "我晚点到",
            "会议改到三点",
            "文件已经发你",
            "明天见",
            "今晚不回家吃饭",
            "已经到楼下了",
            "请稍等",
            "马上开始",
        ),
    },
    "get_weather": {"city": ("北京", "上海", "广州", "成都", "杭州")},
    "open_app": {"app": ("日历", "音乐", "地图", "计算器")},
}

NORMAL_REQUIRED: dict[str, tuple[str, ...]] = {
    intent: tuple(slot_values) for intent, slot_values in NORMAL_VALUES.items()
}

TRAIN_NORMAL_TEMPLATES: dict[str, tuple[str, ...]] = {
    "set_alarm": (
        "帮我把闹钟设到{time}",
        "定一个{time}的闹钟",
        "{time}叫我起床",
        "请在{time}提醒我起床",
        "把起床闹钟改到{time}",
    ),
    "set_timer": (
        "帮我定一个{duration}的计时器",
        "计时{duration}，开始吧",
        "倒计时{duration}",
        "请在{duration}后提醒我",
        "设置一个{duration}的倒计时",
    ),
    "set_ac": (
        "把{room}的空调调到{temperature}",
        "给{room}开空调，温度设成{temperature}",
        "{room}空调调成{temperature}",
        "请把{room}空调设置为{temperature}",
        "打开{room}的空调并调到{temperature}",
    ),
    "navigate": (
        "导航去{destination}",
        "带我去{destination}",
        "帮我规划到{destination}的路线",
        "我想去{destination}，开始导航",
        "请导航到{destination}",
    ),
    "play_music": (
        "播放{song}",
        "我想听{song}",
        "放一首{song}",
        "来一首{song}吧",
        "请播放歌曲{song}",
    ),
    "send_message": (
        "给{contact}发消息说{content}",
        "告诉{contact}：{content}",
        "帮我给{contact}发一条{content}的消息",
        "给{contact}发条信息，内容是{content}",
        "替我告诉{contact}，{content}",
    ),
    "get_weather": (
        "{city}{date}天气怎么样",
        "帮我查一下{city}{date}的天气",
        "{date}去{city}要带伞吗",
        "请问{city}{date}会下雨吗",
        "查一下{city}{date}气温",
    ),
    "open_app": (
        "打开{app}",
        "帮我启动{app}",
        "请打开{app}应用",
        "我想用{app}",
        "把{app}打开",
    ),
}

# Weather examples need a second slot. Add it only to that intent during expansion.
TRAIN_EXTRA_VALUES: dict[str, dict[str, tuple[str, ...]]] = {
    "get_weather": {"date": ("今天", "明天", "后天", "周末")}
}

DEV_NORMAL_TEMPLATES: dict[str, tuple[str, ...]] = {
    "set_alarm": (
        "能不能帮我把闹钟安排在{time}",
        "我需要在{time}起床，请设个闹钟",
        "麻烦把闹钟定在{time}",
    ),
    "set_timer": (
        "可以帮我开一个{duration}的计时器吗",
        "我需要倒计时{duration}，请开始",
        "麻烦计时{duration}",
    ),
    "set_ac": (
        "请将{room}的空调温度设定为{temperature}",
        "能把{room}空调调成{temperature}吗",
        "我希望{room}空调保持在{temperature}",
    ),
    "navigate": (
        "可以带我导航到{destination}吗",
        "请帮我规划前往{destination}的路线",
        "我需要导航至{destination}",
    ),
    "play_music": (
        "可以播放一首{song}吗",
        "麻烦放一下{song}",
        "请为我播放歌曲{song}",
    ),
    "send_message": (
        "可以帮我告诉{contact}{content}吗",
        "请替我向{contact}发送消息：{content}",
        "麻烦给{contact}留言说{content}",
    ),
    "get_weather": (
        "可以告诉我{city}{date}的天气吗",
        "想知道{city}{date}天气如何",
        "请查询{city}{date}的天气预报",
    ),
    "open_app": (
        "可以帮我打开{app}吗",
        "麻烦启动一下{app}",
        "请把{app}应用打开",
    ),
}

TEST_NORMAL_TEMPLATES: dict[str, tuple[str, ...]] = {
    "set_alarm": (
        "请为我设置{time}的闹钟",
        "将我的闹钟设定在{time}",
        "安排一个{time}响铃的闹钟",
    ),
    "set_timer": (
        "请开启{duration}计时",
        "为我设置{duration}倒计时",
        "计时器设定为{duration}",
    ),
    "set_ac": (
        "将{room}空调温度调节至{temperature}",
        "{room}的空调请设为{temperature}",
        "我需要{room}空调达到{temperature}",
    ),
    "navigate": (
        "规划一条前往{destination}的导航路线",
        "请带我前往{destination}",
        "为我导航至{destination}",
    ),
    "play_music": (
        "请点播歌曲{song}",
        "现在播放{song}这首歌曲",
        "为我播放音乐{song}",
    ),
    "send_message": (
        "请通知{contact}：{content}",
        "给{contact}发送一条内容为{content}的消息",
        "替我转告{contact}，{content}",
    ),
    "get_weather": (
        "请提供{city}{date}的天气信息",
        "{city}{date}的天气预报是什么",
        "查询{city}{date}天气状况",
    ),
    "open_app": (
        "启动应用程序{app}",
        "请运行{app}",
        "将应用{app}打开",
    ),
}

TRAIN_CLARIFY: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("set_alarm", "帮我设个闹钟", ("time",)),
    ("set_alarm", "我想定一个起床闹钟", ("time",)),
    ("set_alarm", "闹钟帮我设置一下", ("time",)),
    ("set_timer", "开一个计时器", ("duration",)),
    ("set_timer", "我想进行倒计时", ("duration",)),
    ("set_timer", "帮我设置倒计时", ("duration",)),
    ("set_ac", "把空调调一下", ("room", "temperature")),
    ("set_ac", "帮我打开空调", ("room", "temperature")),
    ("set_ac", "调一下室内温度", ("room", "temperature")),
    ("navigate", "帮我导航一下", ("destination",)),
    ("navigate", "带我过去", ("destination",)),
    ("navigate", "我想去个地方", ("destination",)),
    ("play_music", "放首歌听听", ("song",)),
    ("play_music", "我想听音乐", ("song",)),
    ("play_music", "来点音乐吧", ("song",)),
    ("send_message", "帮我发条消息", ("contact", "content")),
    ("send_message", "给联系人发个信息", ("contact", "content")),
    ("send_message", "我要发一条消息", ("contact", "content")),
    ("get_weather", "明天天气怎么样", ("city",)),
    ("get_weather", "帮我查一下天气", ("city",)),
    ("get_weather", "今天会下雨吗", ("city",)),
    ("open_app", "帮我打开一个应用", ("app",)),
    ("open_app", "我想启动一个软件", ("app",)),
    ("open_app", "打开一个程序", ("app",)),
)

DEV_CLARIFY: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("set_alarm", "设一个闹钟吧", ("time",)),
    ("set_alarm", "闹钟功能帮我打开一下", ("time",)),
    ("set_timer", "开始一个计时", ("duration",)),
    ("set_timer", "我需要进行倒计时", ("duration",)),
    ("set_ac", "空调帮我设置下", ("room", "temperature")),
    ("set_ac", "请调整一下空调", ("room", "temperature")),
    ("navigate", "请开始导航", ("destination",)),
    ("navigate", "能帮我带路吗", ("destination",)),
    ("play_music", "请播放音乐", ("song",)),
    ("play_music", "我想放首歌", ("song",)),
    ("send_message", "请帮我传个话", ("contact", "content")),
    ("send_message", "请帮我发条信息", ("contact", "content")),
    ("get_weather", "请告诉我天气", ("city",)),
    ("get_weather", "外面天气如何", ("city",)),
    ("open_app", "运行一下程序", ("app",)),
    ("open_app", "请打开一个软件", ("app",)),
    ("set_ac", "空调好像没调好", ("room", "temperature")),
    ("send_message", "能替我发个消息吗", ("contact", "content")),
    ("navigate", "帮我领个路吧", ("destination",)),
    ("open_app", "打开一个应用程序", ("app",)),
)

TEST_CLARIFY: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("set_alarm", "给我设置闹钟", ("time",)),
    ("set_alarm", "闹钟需要定一下", ("time",)),
    ("set_alarm", "把闹钟功能打开并设置", ("time",)),
    ("set_alarm", "我需要一个闹钟", ("time",)),
    ("set_timer", "请启动计时功能", ("duration",)),
    ("set_timer", "帮我开一下倒计时", ("duration",)),
    ("set_timer", "我要使用计时器", ("duration",)),
    ("set_timer", "计时功能怎么设置", ("duration",)),
    ("set_ac", "把空调处理一下", ("room", "temperature")),
    ("set_ac", "请打开并调节空调", ("room", "temperature")),
    ("set_ac", "空调需要设置", ("room", "temperature")),
    ("set_ac", "帮我控制一下空调", ("room", "temperature")),
    ("navigate", "请给我安排导航", ("destination",)),
    ("navigate", "把导航打开吧", ("destination",)),
    ("navigate", "我开始需要路线了", ("destination",)),
    ("navigate", "请提供导航", ("destination",)),
    ("play_music", "请播放一些歌曲", ("song",)),
    ("play_music", "打开音乐播放功能", ("song",)),
    ("play_music", "我想听一首歌", ("song",)),
    ("play_music", "来点音乐", ("song",)),
    ("send_message", "有空帮我发条信息", ("contact", "content")),
    ("send_message", "请传一条消息", ("contact", "content")),
    ("send_message", "我需要发送信息", ("contact", "content")),
    ("send_message", "帮我联系一个人", ("contact", "content")),
    ("get_weather", "外面天气怎么样", ("city",)),
    ("get_weather", "请查一下天气预报", ("city",)),
    ("get_weather", "天气信息告诉我", ("city",)),
    ("get_weather", "我想知道天气", ("city",)),
    ("open_app", "打开一个应用", ("app",)),
    ("open_app", "启动一个程序", ("app",)),
    ("open_app", "我需要运行软件", ("app",)),
    ("open_app", "请展示应用列表并打开一个", ("app",)),
    ("set_alarm", "请设置提醒闹钟", ("time",)),
    ("set_timer", "想设置提醒计时", ("duration",)),
    ("send_message", "帮我通知一个人", ("contact", "content")),
)

TRAIN_REJECT: tuple[str, ...] = (
    "打开客厅窗帘",
    "把卧室窗帘拉上",
    "锁一下大门",
    "检查门锁状态",
    "启动扫地机器人",
    "让扫地机器人回充",
    "打开电视",
    "把音量调大",
    "调亮书房台灯",
    "关闭阳台灯",
    "启动洗衣机",
    "预约洗衣服",
    "煮一锅米饭",
    "预热烤箱",
    "烧一壶水",
    "帮我泡杯咖啡",
    "给花浇水",
    "给猫喂食",
    "量一下血压",
    "记录体重",
    "点一份外卖",
    "预订外卖配送",
    "订两张电影票",
    "买一张火车票",
    "查一下快递到哪了",
    "给张三发一封邮件",
    "给妈妈打个电话",
    "发起视频会议",
    "拍一张照片",
    "录一段语音",
    "把人民币换算成美元",
    "查询今天的汇率",
    "推荐一个菜谱",
    "写一首关于春天的诗",
    "用Python写一个排序程序",
    "解这道数学题",
    "总结这篇文章",
    "翻译这句话",
    "分析苹果公司的股票",
    "判断我是不是感冒了",
)

DEV_REJECT: tuple[str, ...] = (
    "拉开门厅窗帘",
    "把车库门打开",
    "切换净化器档位",
    "给厨房消毒",
    "打开微波炉",
    "烤一个面包",
    "启动洗碗机",
    "给鱼缸换水",
    "帮宠物梳毛",
    "测量心率",
    "记录睡眠数据",
    "订购一束鲜花",
    "买演唱会门票",
    "预订体育场座位",
    "查询护照办理进度",
    "拨打电话给李四",
    "发起群聊语音通话",
    "录屏十分钟",
    "计算两个矩阵的乘积",
    "解释量子纠缠",
)

TEST_REJECT: tuple[str, ...] = (
    "打开浴室窗帘",
    "关闭厨房窗帘",
    "给前门上锁",
    "解锁汽车后备箱",
    "让扫拖机器人开始拖地",
    "打开投影仪",
    "调高耳机音量",
    "打开客厅电视",
    "换一个电视频道",
    "启动烘干机",
    "启动烤箱自清洁",
    "帮我煮鸡蛋",
    "启动面包机",
    "给绿萝施肥",
    "给狗准备晚餐",
    "测一下血糖",
    "记录今天的步数",
    "帮我订披萨外卖",
    "买三张话剧票",
    "预订机场贵宾厅",
    "查询签证进度",
    "给王五发一封电子邮件",
    "拨打客服电话",
    "开启屏幕录制",
    "扫描这份文件",
    "把图片转换为PDF",
    "计算圆的面积",
    "证明勾股定理",
    "写一封求职信",
    "写一个网页爬虫",
    "总结这份合同",
    "把这段法语翻译成中文",
    "预测明天黄金价格",
    "分析我的体检报告",
    "帮我配一副眼镜",
)

DEV_OOD_VALUES: dict[str, dict[str, tuple[str, ...]]] = {
    "book_flight": {
        "destination": ("上海", "成都", "深圳", "西安"),
        "date": ("明天", "周五", "下周一", "12月30日"),
    },
    "transfer_money": {
        "recipient": ("小王", "妈妈", "张三", "李四"),
        "amount": ("500元", "1000元", "200元", "888元"),
    },
    "translate_text": {
        "target_language": ("英文", "日语", "法语", "德语"),
        "text": ("早上好", "谢谢", "明天见", "请帮我一下"),
    },
}

DEV_OOD_TEMPLATES: dict[str, tuple[str, ...]] = {
    "book_flight": (
        "帮我订一张去{destination}的机票，日期是{date}",
        "请给我预订{date}飞往{destination}的航班",
        "我想买{date}去{destination}的飞机票",
        "能不能帮我安排{date}到{destination}的机票",
        "麻烦预订一张{date}从本地去{destination}的机票",
        "请帮我查并预订{destination}{date}的航班",
        "我要订{date}飞{destination}的机票",
        "为我购买一张去{destination}的机票，{date}出发",
    ),
    "transfer_money": (
        "给{recipient}转账{amount}",
        "请向{recipient}转{amount}",
        "帮我给{recipient}汇{amount}",
        "我想给{recipient}转一笔{amount}",
        "麻烦从我账户转{amount}给{recipient}",
        "向{recipient}的账户支付{amount}",
        "请给{recipient}打款{amount}",
        "替我转账{amount}给{recipient}",
    ),
    "translate_text": (
        "把{text}翻译成{target_language}",
        "请将{text}译成{target_language}",
        "把{text}用{target_language}怎么说",
        "帮我翻译：{text}，目标语言是{target_language}",
        "请给{text}提供{target_language}译文",
        "将{text}转换成{target_language}表达",
        "我想知道{text}的{target_language}翻译",
        "把{text}翻成{target_language}",
    ),
}

ASR_RULES: dict[str, dict[str, Any]] = {
    "train_v1": {
        "replacements": {
            "我": "窝",
            "你": "泥",
            "的": "得",
            "是": "事",
            "在": "再",
            "到": "倒",
            "帮": "邦",
            "设": "社",
            "定": "订",
            "放": "房",
            "调": "条",
            "开": "凯",
            "关": "观",
            "点": "店",
            "天": "田",
            "气": "汽",
            "明": "名",
            "去": "取",
            "听": "厅",
            "找": "沼",
            "说": "硕",
            "查": "茶",
        },
        "fillers": ("嗯", "那个", "呃"),
    },
    "dev_v1": {
        "replacements": {
            "我": "握",
            "你": "拟",
            "的": "德",
            "是": "市",
            "在": "载",
            "到": "道",
            "帮": "邦",
            "设": "涉",
            "定": "锭",
            "放": "访",
            "调": "挑",
            "开": "凯",
            "关": "官",
            "点": "典",
            "天": "添",
            "气": "器",
            "明": "鸣",
            "去": "趣",
            "听": "停",
            "找": "照",
            "说": "朔",
            "查": "察",
        },
        "fillers": ("啊", "嗯哼", "然后"),
    },
    "test_v1": {
        "replacements": {
            "我": "卧",
            "你": "尼",
            "的": "德",
            "是": "室",
            "在": "灾",
            "到": "盗",
            "帮": "镑",
            "设": "麝",
            "定": "腚",
            "放": "仿",
            "调": "迢",
            "开": "慨",
            "关": "冠",
            "点": "掂",
            "天": "恬",
            "气": "弃",
            "明": "铭",
            "去": "觑",
            "听": "烃",
            "找": "诏",
            "说": "烁",
            "查": "槎",
        },
        "fillers": ("喂", "呃嗯", "就那个"),
    },
}

_PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:]+")


def _stable_unit(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _stable_index(text: str, modulo: int) -> int:
    return hashlib.sha256(text.encode("utf-8")).digest()[0] % modulo


def _record(
    *,
    sample_id: str,
    group_id: str,
    split: str,
    subset: str,
    query: str,
    gold: Any,
    template_id: str,
    construction: str,
    task_type: str,
    history: list[dict[str, str]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "group_id": group_id,
        "source": "self_authored",
        "source_record_id": sample_id,
        "source_revision": VERSION,
        "split": split,
        "subset": subset,
        "task_type": task_type,
        "query": query,
        "history": history or [],
        "gold": gold,
        "template_id": template_id,
        "construction": construction,
        **({"metadata": metadata} if metadata else {}),
    }


def _expand_train_normal() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for intent, templates in TRAIN_NORMAL_TEMPLATES.items():
        slot_values = dict(NORMAL_VALUES[intent])
        slot_values.update(TRAIN_EXTRA_VALUES.get(intent, {}))
        slot_names = tuple(slot_values)
        for template_index, template in enumerate(templates):
            for combo in itertools.product(*(slot_values[name] for name in slot_names)):
                slots = dict(zip(slot_names, combo, strict=True))
                query = template.format(**slots)
                digest = hashlib.sha1(query.encode("utf-8")).hexdigest()[:10]
                template_id = f"train_{intent}_t{template_index}"
                rows.append(
                    _record(
                        sample_id=f"syn_train_{intent}_{digest}",
                        group_id=f"syn_grp_train_{intent}_t{template_index}",
                        split="train",
                        subset="train",
                        query=query,
                        gold={"intent": intent, "slots": slots},
                        template_id=template_id,
                        construction="template_generation",
                        task_type="standard",
                    )
                )
    return rows


def _one_per_template(
    *,
    templates: dict[str, tuple[str, ...]],
    values: dict[str, dict[str, tuple[str, ...]]],
    split: str,
    subset: str,
    construction: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for intent, intent_templates in templates.items():
        if split == "dev" and intent in DEV_OOD_TEMPLATES:
            slot_values = values[intent]
        else:
            slot_values = dict(NORMAL_VALUES[intent])
            slot_values.update(TRAIN_EXTRA_VALUES.get(intent, {}))
        slot_names = tuple(slot_values)
        for template_index, template in enumerate(intent_templates):
            slots = {
                name: slot_values[name][(template_index + offset) % len(slot_values[name])]
                for offset, name in enumerate(slot_names)
            }
            query = template.format(**slots)
            digest = hashlib.sha1(query.encode("utf-8")).hexdigest()[:10]
            template_id = f"{split}_{subset}_{intent}_t{template_index}"
            rows.append(
                _record(
                    sample_id=f"syn_{split}_{subset}_{intent}_{digest}",
                    group_id=f"syn_grp_{template_id}",
                    split=split,
                    subset=subset,
                    query=query,
                    gold={"intent": intent, "slots": slots},
                    template_id=template_id,
                    construction=construction,
                    task_type="standard",
                )
            )
    return rows


def _clarify_rows(
    split: str,
    rows_spec: Iterable[tuple[str, str, tuple[str, ...]]],
    *,
    subset: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, (intent, query, missing_slots) in enumerate(rows_spec):
        template_id = f"{split}_{subset}_clarify_{intent}_{index}"
        rows.append(
            _record(
                sample_id=f"syn_{split}_{subset}_clarify_{index:03d}",
                group_id=f"syn_grp_{template_id}",
                split=split,
                subset=subset,
                query=query,
                gold={"intent": "clarify", "missing_slots": list(missing_slots)},
                template_id=template_id,
                construction="clarify_template",
                task_type="clarify",
                metadata={"target_intent": intent},
            )
        )
    return rows


def _reject_rows(split: str, queries: Iterable[str], *, subset: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, query in enumerate(queries):
        template_id = f"{split}_{subset}_reject_{index}"
        rows.append(
            _record(
                sample_id=f"syn_{split}_{subset}_reject_{index:03d}",
                group_id=f"syn_grp_{template_id}",
                split=split,
                subset=subset,
                query=query,
                gold={"intent": "reject", "slots": {}},
                template_id=template_id,
                construction="reject_template",
                task_type="reject",
            )
        )
    return rows


def generate_synthetic_records() -> list[dict[str, Any]]:
    """Generate all self-authored records used by the v1 benchmark."""

    records = _expand_train_normal()
    records.extend(_clarify_rows("train", TRAIN_CLARIFY, subset="train"))
    records.extend(_reject_rows("train", TRAIN_REJECT, subset="train"))

    records.extend(
        _one_per_template(
            templates=DEV_NORMAL_TEMPLATES,
            values=NORMAL_VALUES,
            split="dev",
            subset="id",
            construction="template_generation",
        )
    )
    records.extend(
        _one_per_template(
            templates=DEV_OOD_TEMPLATES,
            values=DEV_OOD_VALUES,
            split="dev",
            subset="ood",
            construction="ood_template_generation",
        )
    )
    records.extend(_clarify_rows("dev", DEV_CLARIFY, subset="boundary"))
    records.extend(_reject_rows("dev", DEV_REJECT, subset="boundary"))

    records.extend(
        _one_per_template(
            templates=TEST_NORMAL_TEMPLATES,
            values=NORMAL_VALUES,
            split="test",
            subset="id",
            construction="template_generation",
        )
    )
    records.extend(_clarify_rows("test", TEST_CLARIFY, subset="boundary"))
    records.extend(_reject_rows("test", TEST_REJECT, subset="boundary"))
    return records


def add_synthetic_asr_noise(text: str, *, rule_version: str, salt: str) -> str:
    """Create deterministic text noise with a version-specific rule table."""

    if rule_version not in ASR_RULES:
        raise ValueError(f"unknown ASR rule version: {rule_version}")
    rules = ASR_RULES[rule_version]
    replacements: dict[str, str] = rules["replacements"]
    compact = _PUNCT_RE.sub("", text)
    chars = list(compact)
    eligible = [index for index, char in enumerate(chars) if char in replacements]
    rate = 0.12 + 0.06 * _stable_unit(f"{rule_version}:{salt}:rate")
    wanted = max(1, round(len(chars) * rate)) if eligible else 0
    digest = hashlib.sha256(f"{rule_version}:{salt}:positions".encode()).digest()
    ranked = sorted(eligible, key=lambda index: (digest[index % len(digest)], index))
    for index in ranked[:wanted]:
        chars[index] = replacements[chars[index]]
    noisy = "".join(chars)

    if _stable_unit(f"{rule_version}:{salt}:filler") < 0.45:
        fillers: tuple[str, ...] = rules["fillers"]
        noisy = fillers[_stable_index(f"{rule_version}:{salt}:choice", len(fillers))] + noisy
    if _stable_unit(f"{rule_version}:{salt}:repeat") < 0.20 and len(noisy) >= 4:
        noisy = noisy[:2] + noisy
    return noisy


def derive_asr_record(
    parent: dict[str, Any],
    *,
    sample_id: str,
    rule_version: str,
) -> dict[str, Any]:
    """Derive a noisy training/evaluation row while preserving its source group."""

    noisy_query = add_synthetic_asr_noise(
        parent["query"],
        rule_version=rule_version,
        salt=parent["sample_id"],
    )
    row = dict(parent)
    row.update(
        {
            "sample_id": sample_id,
            "query": noisy_query,
            "construction": "synthetic_asr",
            "task_type": "synthetic_asr",
            "template_id": parent.get("template_id"),
            "noise_parent": parent["sample_id"],
            "noise_rule_version": rule_version,
        }
    )
    return row
