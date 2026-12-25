"""Independent, hand-authored external Stage 15 language audit (CPU only).

The frozen JSON is an external test only: never choose a threshold, fit a
vocabulary, train gate/teacher/student, or mine errors for the same candidate
from this file. Use the internal V2 calibration before evaluating the external
frozen set. This is a purposive scenario suite, not an IID real-user sample.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from openskydive.duplex import APP_NAMES, APP_SYNONYMS, RECALL
from openskydive.duplex import fast_planner as fp
from openskydive.duplex import streams as runtime
from openskydive.duplex.train import build_planner_datasets, partition_calibration_groups

OUT = ROOT / "research" / "duplex_language_v2_independent.json"

DATA = r"""

# single navigation; 40
mail || 收件箱今天需要先核对，帮我把邮件窗口打开。
calendar || 帮我把今天的日期安排显示出来，去日历这个应用。
files || 先让我看看云盘界面，别的暂时不用。
terminal || 我想观察黑色终端界面，把终端前置即可。
notes || 便签这一项能替我点开吗？
notepad || 现在想看一眼文本编辑界面，请进入记事本。
calc || 手头的数字稍后要算，先把计算器调出来。
settings || 我要找偏好配置，把设置面板显示在前面。
mail || 请别在这儿停留了，直接给我呈现邮箱的主窗口。
calendar || 来看看今天日程的情况，只需要启动日历。
files || 文档还没整理，劳烦现在进入网盘窗口。
terminal || 给我叫出命令行工具，我自己来处理后续。
notes || 待办列表可能记在便笺上，先打开便签看看。
notepad || 需要一个空白编辑空间，把记事本唤出来就行。
calc || 屏幕上能不能换成算账的小工具？我指计算器。
settings || 我接着要处理配置，请转去设置应用。
mail || 下一件要处理的是邮件，请让这个应用成为前台。
calendar || 今天不急着改东西，先把日历给我显示一下。
files || 帮我转到资料所在的云盘应用，停在那里。
terminal || 把桌面焦点交给终端窗口，谢谢。
notes || 待办先放一放，把便签窗口切过来。
notepad || 让我看看记事本的编辑区，不必在那里输入。
calc || 先呈现计算器的按键页面，等我进一步指令。
settings || 只需打开控制面板这一项，后面我自己设置。
mail || 想先查收已有信息，麻烦把收件箱界面带出来。
calendar || 把焦点移至行程表所在的日历，当前页面不要继续操作。
files || 待会儿要查看网盘，先保证云盘在最前。
terminal || 我正在准备一条命令，需要终端窗口位于前面。
notes || 先准备记录用的便签界面，先不要落字。
notepad || 请仅打开文本编辑器，保持现有内容原样。
calc || 算一下数据之前，替我启动一下计算器本体。
settings || 麻烦把配置工具窗口展示出来，暂不需要调整任何控件。
mail || 从桌面进邮箱看看入口是否正常，就到邮件页面。
calendar || 我接下来会确认约会时间，所以先切日历。
files || 刚想起来有资料在云端，把云盘前置就好。
terminal || 我需要用到控制台，直接打开终端不要运行命令。
notes || 麻烦来到笔记用的便签窗口，我稍后补充内容。
notepad || 先准备空文档；打开记事本后等我。
calc || 我想自己点计算键，请把计算器窗口放到眼前。
settings || 去偏好设置页面待命，不改动设置值。
# ordered pairs; 60
mail;calendar || 我准备先检查邮件界面，接下来查看日期安排并停在日历。
files;notes || 先让我看看云盘的窗口，之后回来打开便签记东西。
settings;terminal || 顺序别颠倒：把设置页展示一遍，下一站是终端。
notepad;calc || 请先将记事本切到前台，用完这个入口后把计算器打开。
notes;mail || 先打开便签给我确认，紧接着切换至邮件窗口。
calendar;files || 我想先看日历，再去云盘页面找资料。
calc;settings || 算账工具应先出现一次，完成打开之后再进入设置。
terminal;notepad || 黑窗口要先看，随后换成文字编辑的记事本。
mail;files || 检查一下邮件入口能正常打开就转去云盘。
calendar;terminal || 从日历开始，随后让我看终端主窗口。
settings;notes || 先给我看配置面板的入口，第二个是便签应用。
notepad;calendar || 第一步打开记事本，下一步请呈现日历界面。
notes;settings || 我想前后对照两个页面，便签是第一项，配置面板是第二项。
files;calc || 去看一下云盘入口后立刻给我展开计算器。
terminal;mail || 需要依次看到命令行界面和邮箱；最后停在邮箱。
calc;notes || 把计算器调出来一次，再移至便签的主界面。
mail;notepad || 先把收件箱打开，之后请进文本编辑器等我。
calendar;settings || 日程工具先切到前台，结束后换去设置窗口。
files;terminal || 云盘入口确认好以后，打开控制台。
notes;calendar || 我打算先整理便签界面，随后转到日历，请按这个次序切。
settings;files || 配置面板打开过一次就行，跟着进入云盘。
notepad;terminal || 文本编辑窗口需要排在前，命令行窗口紧随其后。
calc;mail || 先给我展示计算器，马上切去收件箱查看。
terminal;calendar || 把终端打开作为第一个操作，接下来前往日历。
notes;files || 先访问便签入口，文章稍后再写；之后到云盘。
mail;settings || 邮件页面先出来，然后我需要来到偏好设置。
calendar;calc || 从日期页面转到算账工具，先实际打开一下日历。
settings;notepad || 我想先看到设置的页面，完成这一步再启动记事本。
files;mail || 先在云盘窗口露个面，之后请进入邮件应用。
calc;terminal || 计算器界面先给我瞧瞧，看过后切去终端。
notepad;notes || 编辑窗口先选记事本，随后选便签作为第二站。
terminal;settings || 列一下顺序并照着做：终端窗口、设置窗口。
notes;calc || 麻烦我先到便签，打开后帮我换到计算器，不用计算。
mail;terminal || 从收信界面开始看，再看黑色的命令行界面。
calendar;notes || 日历启动一次以后就跳到便签；两个都要出现。
files;notepad || 先把资料入口云盘带到最前面，再给我记事本窗口。
settings;calendar || 想先了解设置面板是什么样子，第二步打开日历。
calc;files || 算账界面先显一下，结束后转到文件所在的云盘。
notepad;mail || 先把文本编辑器显示出来，我接下来要到邮件。
terminal;notes || 以终端作为起始应用，然后请把便签显示出来。
mail;calc || 先查看一下邮件窗口是否已经显示，再进入计算器。
notes;notepad || 我想依序进入两个编辑工具，先便签，记事本压轴。
calendar;mail || 第一个展示日程安排，接着展示收件箱。
files;settings || 前面请从云盘开始打开，最后把焦点留给控制面板。
settings;calc || 先让配置工具露面一次，另一项是计算器，请随后打开。
terminal;files || 命令行没有下一条命令；打开终端后就转去云盘。
calc;calendar || 麻烦先打开算账工具，日期的事安排在它之后。
notepad;settings || 首先显示记事本入口，确认打开后把设置提上来。
notes;terminal || 便签先进入，终端在第二步进入，给我这两次切换。
mail;notes || 收件箱访问在前面，第二项工作是开启便签。
calendar;notepad || 先打开日程工具让我看到一下，再到记事本的位置。
files;calendar || 先打开网盘的应用界面，我下一步去日历。
settings;mail || 先进入设置面板，紧跟着打开邮箱查看。
calc;notepad || 把计算器叫出来作第一个窗口，最后留在记事本。
terminal;calc || 终端打开后，切到计算器等我输入数字。
notepad;files || 我需要实际打开记事本和云盘各一次，顺序如此。
notes;mail || 手头先要检查便签界面，再让我转入收信工具。
mail;calendar || 先进入邮箱这个应用，别直接去日历；邮箱显示后才进日历。
calendar;files || 日历是现在要开的窗口，打开它之后再开网盘。
files;terminal || 先确认资料库窗口已经打开，再将注意力切换到命令行。
# ordered triples and repeated navigation; 40
mail;calendar;notes || 上午工作环境先走邮箱，接着看日程，最后打开便签。
files;settings;calc || 按我说的次序访问三个工具：云盘先，设置居中，计算器最后。
terminal;notepad;mail || 控制台先显示一下，下一次切换记事本，完成后去邮件。
settings;files;calendar || 第一个窗口看配置，第二个找云盘，第三个切换日期页面。
notes;mail;terminal || 帮我把便签、收件箱、终端按这个顺序都实际打开。
calc;calendar;files || 先看数字计算器，再去行程安排，接下来进入云盘。
notepad;notes;settings || 文本编辑先到记事本，随后便签，最后请展示配置面板。
calendar;terminal;calc || 从日期界面起步，到命令行停一下，再来到计算器。
mail;files;notepad || 先去邮件窗口，第二步给我资料库，第三步进入记事本。
settings;calc;terminal || 设置界面需要头一个检查，接着打开计算器，收尾切到终端。
notes;settings;mail || 把待办便签先前置，然后配置界面，再来邮件工具。
files;mail;calendar || 我想从网盘窗口走到邮箱，再走到日历，请三者都访问。
terminal;calendar;notes || 命令行界面开过以后查看日期页面，紧跟着来便签。
calc;notepad;files || 算账工具排首位，记事本排第二位，云盘排末位。
notepad;mail;settings || 麻烦记事本先入场，其次邮箱，偏好设置最后打开。
calendar;notes;terminal || 日期工具开始，第二项便签应用，第三项终端界面。
mail;settings;mail || 请先打开邮件，然后看设置页面，结束后返回邮件。
calendar;files;calendar || 日历窗口先显示，再去云盘，最后重新回到日历。
files;notes;files || 资料库先访问一下，紧接着便签，随后返回资料库。
terminal;calc;terminal || 终端先开起来，途中进计算器一次，之后回终端。
notes;mail;notes || 我需要便签和邮箱的对照，便签开始，邮箱居中，再回来便签。
notepad;settings;notepad || 从记事本起步去设置，完成后一定切回原先的记事本。
calc;calendar;calc || 第一站计算器，第二站日程，第三站重新回计算器。
settings;terminal;settings || 把配置界面显出来，然后去黑窗口看看，再回配置界面。
mail;mail;calendar || 邮件入口请连续打开两次，之后切日历。
notes;notes;files || 先打开便签这个应用两遍，云盘放在这两次之后。
terminal;terminal;notepad || 请执行两次打开终端的指令，再执行一次打开记事本。
settings;settings;calc || 两次打开设置后，再来计算器，操作不要合并。
calendar;calendar;mail || 先要日历的打开步骤重复一下，完成两次再进邮件。
files;files;notes || 云盘的入口要重新打开一次，两个云盘步骤结束后换便签。
notepad;calc;notes || 先来到记事本，然后找到计算器，最后把便签放在前台。
terminal;mail;notepad || 第一件事打开命令行，邮件居于中间，随后文本编辑器。
files;terminal;settings || 网盘主窗口、终端及设置，请依此三次换窗。
calendar;calc;mail || 先日期应用，再算账应用，邮件留作第三项。
notes;calendar;files || 帮我走一遍便签到日历、日历到云盘的流程。
settings;notes;terminal || 顺序是配置页面、便签工具、终端窗口，一个都别跳。
mail;notepad;settings || 先显示邮箱，然后记事本界面出现一次，最终到设置。
calc;files;terminal || 我需要依次看计算器、网盘和终端，不要求其它动作。
notepad;calendar;notes || 打开文本编辑器，接下来打开日历，最后访问备忘录。
terminal;settings;mail || 把终端举到最前，下一项配置窗口，最后一项收件箱。
# revisions and negation; 40
mail || 我本来准备开日历，但现在只需要邮箱，日历不必打开。
settings || 请略过计算器；真正要看的界面是设置。
notes || 刚要进入网盘又改变想法，目标改到便签即可。
calendar || 不是终端页面，我要显示的是日期工具日历。
notepad || 便签先不考虑，直接进入记事本完成这次指令。
calc || 原先想看邮件，现在确定要的其实是计算器。
files || 不用把设置打开，帮我将焦点放到云盘。
terminal || 记事本的请求作废，换成呼出终端窗口。
mail || 两个候选应用原本是便签和邮箱，最后只选邮箱。
calendar || 如果你听到我先前说计算器，那句不要算数；进入日历。
notes || 打开终端这句话撤回，便签才是我要的入口。
settings || 我改主意了，先别启动网盘，启动设置就好。
calc || 邮箱放到下一次再看，这次请只来计算器。
notepad || 日历不是本次的目标，实际应该打开记事本。
terminal || 不要去云盘那里，控制台才是现在要打开的。
files || 开始时想访问邮件，不过先不做；切到云盘。
mail;calendar || 别开终端；改为先邮件后日历，按新顺序。
notes;files || 计算器那一项取消，本轮先便签再云盘。
settings;notepad || 不需要日历的原任务了，请改成设置随后记事本。
calendar;mail || 原来的云盘指令不再做，新的安排从日历走到邮件。
calc;terminal || 把刚想的便签丢掉；先开计算器，然后切到命令行。
terminal;settings || 不要执行邮件那一步，新顺序是终端、设置。
notepad;notes || 本来要去计算器，作废！改为先记事本再便签。
files;calendar || 终端访问先取消，改为云盘和日历依次出现。
mail || 我说过想看设置，纠正一下，这回去收件箱。
notes || 报的是日历没错，但现在我选择便签作为新的目标。
calc || 请忽略前面的云盘，把计算器马上打开。
notepad || 唤出便签的计划取消掉，帮我改开文本编辑器。
terminal || 此刻需要命令行，别把我带到邮件窗口。
settings || 不是要记录文字，不去记事本，我要设置。
calendar || 不再去便签记事；请打开日程安排工具。
files || 听我重新确认：计算器取消，真正要来的是资料库。
mail || 不用了，前边说的终端不要管，换邮箱。
notes || 邮件不用在这一轮出现，便签一个窗口便够了。
calc || 我刚才提到日历只是顺口一说，请到算账工具。
notepad || 设置不用开了，去记事本就可以，只有这一项。
terminal || 前置应用不要选日历，应该是命令行工具。
files || 我没有让你去便签，实际上是需要云盘界面。
calendar || 网盘那个想法不要了，把日历叫出来看看。
settings || 最开始说的邮件当我没说，打开配置面板。
# literal saved; 20
notes;save:清晨任务A17 || 请打开便签，把「清晨任务A17」写好并保存。
notepad;save:样品复核完成 || 到记事本把「样品复核完成」作为文本保存下来。
notes;save:周四十点复盘 || 替我在便签窗口保存文字「周四十点复盘」。
notepad;save:本页先验收 || 麻烦访问记事本，写下「本页先验收」，完成后保存。
notes;save:蓝色标记已检查 || 先展示便签，随即输入「蓝色标记已检查」，并将文字保存。
notepad;save:草案Q已阅读 || 在记事本编辑区留下「草案Q已阅读」，不要漏掉保存操作。
notes;save:留待晚些确认 || 便签现在需要新记录，请保存「留待晚些确认」。
notepad;save:会议桌旁的材料 || 帮我启动记事本并录入「会议桌旁的材料」，记得保存文本。
notes;save:项目清单07 || 用便签记这一行「项目清单07」，然后保存好。
notepad;save:记录室温26度 || 打开文本编辑器，将「记录室温26度」输入进去，最后保存。
notes;save:重新核对B版 || 现在到了记便签的时候，请前往便签，写入「重新核对B版」并保存。
notepad;save:下一轮见周报 || 请打开记事本把文字「下一轮见周报」保存为这一轮记录。
notes;save:保持这行原样 || 切换到便签并保存「保持这行原样」。
notepad;save:编号X04已读 || 先把记事本叫出来，录入「编号X04已读」且保存内容。
notes;save:观察区不变 || 麻烦把便签入口打开，写下这几个字「观察区不变」再保存。
notepad;save:第一次记录结束 || 在记事本页面记录「第一次记录结束」，完成写入以后保存。
notes;save:测试日期待补 || 我要留个便签；打开它，保存「测试日期待补」即可。
notepad;save:先别打开邮件 || 到记事本保存原句「先别打开邮件」，引号内仅是文字。
notes;save:设置暂时不动 || 将「设置暂时不动」原封不动保存到便签。
notepad;save:文件标记Beta9 || 进入记事本，把「文件标记Beta9」录进编辑器并保存。
# literal draft; 20
notes;draft:暂录提纲C3 || 便签打开以后，只把「暂录提纲C3」录入，暂不保存。
notepad;draft:初稿乙六 || 进记事本，把「初稿乙六」作为草稿输入，别保存。
notes;draft:待确定名单 || 麻烦去便签，仅输入「待确定名单」，不要保存它。
notepad;draft:晚间备选方案 || 打开记事本，只输入「晚间备选方案」，保存稍后再做。
notes;draft:草图第02页 || 把便签界面带出来，临时写下「草图第02页」，不保存。
notepad;draft:文字仍需复阅 || 去记事本输入「文字仍需复阅」，请不要保存文本。
notes;draft:计划尚未批准 || 现在用便签暂记「计划尚未批准」，只写草稿。
notepad;draft:手动确认之前 || 先开记事本，只写草稿「手动确认之前」，我另外决定何时保存。
notes;draft:第二阶段待定 || 仅在便签里输入文字「第二阶段待定」，不用保存。
notepad;draft:草案标记X5 || 打开文字编辑工具记事本，输入「草案标记X5」后别保存。
notes;draft:午后重看材料 || 给我打开便签并暂时输入「午后重看材料」，先别保存。
notepad;draft:下一项稍候 || 去文本编辑器录入「下一项稍候」，本次不保存。
notes;draft:日历先别打开 || 到便签只输入「日历先别打开」这段文本，别保存。
notepad;draft:不要改设置 || 到记事本只输入文字「不要改设置」，不保存。
notes;draft:仅供复核页三 || 便签中先填「仅供复核页三」，不要做保存。
notepad;draft:标本观察初稿 || 请启动记事本写一行「标本观察初稿」，只输入而不保存。
notes;draft:临时工作清单83 || 请让便签前置，草稿区录入「临时工作清单83」，等等再保存。
notepad;draft:表格要再检查 || 用记事本临时写「表格要再检查」，这次不用保存。
notes;draft:暂不发布的文字 || 我想看便签里刚输入的「暂不发布的文字」，请只写入，不保存。
notepad;draft:记录结点尚未定 || 将记事本打开，录入「记录结点尚未定」但先不保存。
# calculations; 25
calc;calc:17+29= || 打开计算器，用里面的数字键得出 17+29= 这一算式结果。
calc;calc:86-43= || 麻烦叫出计算器，按一下这个减法：86-43=。
calc;calc:13*9= || 去算账工具上演示乘法 13*9=，请实际列出按键操作。
calc;calc:41+38= || 需要核对一次加法，把计算器带出来完成 41+38=。
calc;calc:92-57= || 进入计算器后输入 92-57=，就是这串按键。
calc;calc:24*6= || 帮我在计算器操作乘以六的式子 24*6=。
calc;calc:18+73= || 我想看到计算界面的 18+73= 结果，请打开计算器来做。
calc;calc:75-28= || 请用计算器完成这道简单减法 75-28=。
calc;calc:22*7= || 需要看到计算器按键后的结果，请在那里敲出 22*7=。
calc;calc:16+48= || 把算账窗口切到前台，按顺序键入 16+48=。
calc;calc:67-19= || 前往计算器窗口，核算 67-19= 的值。
calc;calc:31*4= || 请启动计算器，这个乘法 31*4= 交给它。
calc;calc:54+27= || 把计算器调来，用实际输入处理 54+27=。
calc;calc:88-21= || 我想利用计算器看一遍 88-21= 的数字。
calc;calc:29*3= || 唤出算账小工具并输入乘式 29*3=。
calc;calc:47+35= || 在计算器界面进行 47+35= 这次求和。
calc;calc:83-46= || 给我打开计算器逐键输入减法 83-46=。
calc;calc:12*8= || 帮忙在计算器里演算 12*8=，最后按等号。
calc;calc:36+57= || 我想核对合计，请叫出计算器按出 36+57=。
calc;calc:74-39= || 请别手算，只打开计算器录入 74-39=。
calc;calc:26*5= || 去计算器用数字和乘号以及等号完成 26*5=。
calc;calc:43+19= || 希望屏幕上出现计算结果，进入计算器输入 43+19=。
calc;calc:91-34= || 有个差额要查，在计算器做 91-34=。
calc;calc:34*2= || 打开计算器，帮我实际操作 34*2= 的乘法。
calc;calc:68+23= || 这两笔要合起来，请在计算器完成 68+23=。
# sliders; 20
settings;slider:17 || 设置面板打开后，把百分比滑杆拖到 17% 的位置。
settings;slider:83 || 需要调节一个比例，先进入设置，再把滑块设置在 83%。
settings;slider:46 || 请来到配置界面，将滑动控制条拉到 46% 处。
settings;slider:29 || 打开设置窗口，拖动其中的滑块直至 29%。
settings;slider:72 || 我打算用七成多的刻度，请去设置把滑块定位为 72%。
settings;slider:58 || 设置界面那个能拖的旋钮，打开页面后调整到 58%。
settings;slider:9 || 麻烦进入设置，让百分比滑块停在 9%。
settings;slider:91 || 把设置面板叫出来，并将那个比例控制杆移动到 91%。
settings;slider:34 || 到设置工具后，给我拖一下滑块到 34% 刻度。
settings;slider:67 || 我需要把设置中的滑动条指针放在 67%，请前往该窗口完成。
settings;slider:12 || 请展示配置窗口，将其中百分比拉杆定格在 12%。
settings;slider:49 || 进入偏好设置，滑块这次调到 49% 就好。
settings;slider:76 || 帮我把设置窗口里的比例条拨至 76% 的点位。
settings;slider:23 || 去设置调整唯一那条滑块，使数值成为 23%。
settings;slider:87 || 先启动设置，接下来把那个百分数控件拉到 87%。
settings;slider:43 || 麻烦到偏好页的位置，移动滑动条直到显示 43%。
settings;slider:6 || 需要接近最低刻度；打开设置然后将滑块调成 6%。
settings;slider:95 || 在设置应用把滑块拖到更靠右的 95%。
settings;slider:37 || 让我看到设置窗口以后，请让拉杆准确停于 37%。
settings;slider:64 || 先切至控制面板，再将滑动百分值定位在 64%。
# toggles, recall & safe mixed actions; 25
settings;toggle_sync || 请在打开设置后点按一次同步开关，不碰其它按钮。
settings;toggle_notify || 进配置工具，切换提醒开关一次。
settings;toggle_turbo || 请展示控制面板，然后点击加速开关那一项。
settings;toggle_sync || 需要改变同步的当前开关状态，在设置中按它一次。
settings;toggle_notify || 到设置查看提醒控件，然后拨动提醒开关。
settings;toggle_turbo || 麻烦唤出配置界面，切一次性能加速开关就停。
settings;toggle_sync;toggle_notify || 打开设置后，先点同步开关，跟着点提醒开关。
settings;toggle_turbo;toggle_sync || 配置页打开以后依次切换加速开关与同步开关。
settings;toggle_notify;slider:57 || 请进入设置，先拨提醒开关再把滑块拖到 57%。
settings;slider:82;toggle_turbo || 先设置面板出现，滑块调整为 82% 后点加速开关。
settings;toggle_sync;toggle_sync || 到设置窗口，连续点两次同步开关，不能合并动作。
settings;toggle_notify;toggle_turbo || 在偏好页打开之后，点提醒开关一次，随后点加速开关一次。
settings;toggle_turbo;slider:39 || 设置面板里先点一下加速开关，再把滑块定位至 39%。
settings;slider:28;toggle_sync || 需要去配置窗口，拉滑块到 28%，随后切同步开关。
recall || 本轮就进入你保存的常用应用入口。
recall || 帮我唤出已经设定为常用的那个窗口。
recall || 就访问常用项，不指定具体软件。
recall || 给我打开原先保存的常用工具。
recall || 只使用已记录的常用应用，给我它的窗口。
calendar;recall || 先访问日历界面，随后打开原有常用项。
mail;recall || 邮件应用打开一下，然后选既有常用应用。
notes;recall || 先打开便签窗口，再去预先存好的常用入口。
recall;calendar || 将常用工具先打开，日期应用日历排在后面。
recall;files || 从已存常用项进入一次，之后给我云盘界面。
recall;notes || 先开常用应用然后再换到便签窗口。
# two literal payloads, mixed order; 10
notes;save:记录甲17;notepad;save:记录乙92 || 先访问便签保存「记录甲17」，完成以后进记事本保存「记录乙92」。
notepad;save:上午整理结果;notes;save:下午复盘提纲 || 到记事本保存「上午整理结果」这一行，第二项是便签，请保存「下午复盘提纲」。
notes;save:清单初页;notepad;save:清单末页 || 打开便签记录并保存「清单初页」，随后打开记事本记录并保存「清单末页」。
notepad;save:任务橙色组;notes;save:任务青色组 || 先打开记事本输入并保存「任务橙色组」，换成便签以后保存「任务青色组」。
notes;draft:备选页九;notepad;draft:备选页八 || 先便签只输入「备选页九」不保存，接下来记事本只输入「备选页八」不保存。
notepad;draft:初稿Z蓝;notes;draft:初稿Z紫 || 去记事本只输入「初稿Z蓝」，不要保存；随后到便签只输入「初稿Z紫」，同样不要保存。
notes;save:第一份要点;notepad;draft:第二份暂录 || 打开便签保存「第一份要点」，完全结束这一项，再换到第二个窗口记事本，只输入「第二份暂录」不保存。
notepad;save:已批准一句;notes;draft:未批准一句 || 先在记事本保存「已批准一句」，完成归档后，转到便签，只输入「未批准一句」不要保存。
notes;draft:等待审核编号;notepad;save:确认编号A80 || 便签中输入「等待审核编号」不要保存；之后换到记事本，第二个任务是保存「确认编号A80」。
notepad;draft:本段稍后处理;notes;save:本项现在保存 || 先打开记事本，只输入「本段稍后处理」且不要保存，完成这部分后前往便签，保存「本项现在保存」。
# unsupported OOD; 70
- || 想看一段本机视频，打开媒体播放器播放示例短片。
- || 用绘画软件创建纯白画布，画一颗橙色的圆。
- || 找一份本地 PDF，把它放到专门的阅读器里。
- || 启动浏览器并给我看看一页关于松树生长的百科。
- || 打开词典应用查一下“经纬”两个字。
- || 我要看上海今日天气，请进入天气小组件。
- || 把电脑的音量混音器调出来，先不改变任何声音。
- || 启动独立相机应用看预览图，不录制。
- || 从照片管理器中查看风景相册缩略图。
- || 打开视频剪辑软件，新建一个空白项目。
- || 用音乐播放器导入一段本地示例曲目。
- || 去地图工具放大某个虚构街区的地图。
- || 电子表格中写三行测试商品名，再求个数量和。
- || 把演示文档软件打开，新建空白幻灯片。
- || 开启画图程序，选中工具栏里的铅笔。
- || 在字体查看器里打开某个默认字体预览。
- || 用日语词典查看“空”这个汉字的解释。
- || 找一款纯离线棋盘程序，打开初始象棋棋局。
- || 进入压缩包查看工具，查看一份样例档案的目录。
- || 我想在日记应用里看一眼上一页的日期。
- || 运行独立的单位换算程序，把一米换成厘米。
- || 用录音剪辑工具打开一条示例音频波形。
- || 到电子书管理器里浏览本地图书封面。
- || 打开天文星图软件看北方天空图。
- || 切到图片浏览器，将示例图片放大到原尺寸。
- || 找到系统时钟应用让我看秒表页面。
- || 我要做几何图，打开动态几何画板。
- || 去数据库查看程序浏览模拟数据表结构。
- || 帮我进入投影演示控制器查看演讲者视图。
- || 打开拼图小游戏，展示第一小关卡。
- || 进入离线翻译程序，准备翻译一段虚构文字。
- || 我需要在文本排版软件查看三段示例文字。
- || 使用扫描件查看工具显示一页测试文件的预览。
- || 给我呈现视频播放器的字幕设置窗口。
- || 这次进入背单词程序，找到一个虚构练习集。
- || 打开离线音频转码软件查看输入格式列表。
- || 需要画流程图，唤出图表绘制工具。
- || 进入文件校验图形工具，看看一份示例校验值。
- || 我想查看桌面照片幻灯，启动相册播放工具。
- || 把代码编辑器展示一下，打开一个空白源码标签页。
- || 用三维建模软件创建一个新的空白工程。
- || 打开发票样例查看器读取演示文件的标题。
- || 请调用时间转换工具显示东京与伦敦的时差示意。
- || 启动桌面录像应用，仅查看它的空闲预览。
- || 在拼写检查软件里查看一个虚构例词的建议。
- || 想要一个计时沙漏，打开专用番茄计时器。
- || 我需要整理思维图，前往脑图编辑器。
- || 启动颜色拾取工具展示色板的灰阶。
- || 用 RSS 阅读客户端浏览一个虚构订阅列表。
- || 去压缩图片工具查看默认的输出质量控件。
- || 把数学绘图软件打开，显示一张空坐标轴。
- || 运行练字练习软件看看它的范字页面。
- || 前往文献管理器，检查一个示例条目。
- || 打开纸牌游戏的选模式界面，不开始新局。
- || 到字符映射表里找一个星形符号。
- || 用乐谱阅读器查看一页空白五线谱。
- || 帮我展开屏幕亮度测试应用的预览区域。
- || 开启像素绘制器看网格模板。
- || 打开邮资计算专用程序查看重量单位选项。
- || 我要做拼版试样，请启动照片排版编辑器。
- || 到桌面文件比较图形程序查看两个虚拟示例的差异。
- || 进个人预算演示应用查看示范图，不输入真实数据。
- || 用离线图像识别演示器查看测试图片识别界面。
- || 打开绘制电路图的编辑器，新建空白页。
- || 去桌面地址簿软件看一份虚构联系人列表。
- || 启动文本转语音工具，先浏览声音的演示列表。
- || 我要看声谱图，唤出频谱分析程序。
- || 在电子印章演示程序中看看空白印模。
- || 请切换到桌面便携词汇卡片练习应用的开始页。
- || 到虚拟地球仪查看完整地球的初始图。

"""

ACTION_CN = {
    **APP_NAMES, "recall": "常用",
    "save":"写入", "draft":"写入", "calc":"计算", "slider":"滑块",
    "toggle_sync":"同步开关", "toggle_notify":"提醒开关", "toggle_turbo":"加速开关",
}
EDITOR = {"notes":"notes_input", "notepad":"notepad_editor"}
OP_KEYS = {"+": "calc_plus", "-": "calc_minus", "*": "calc_mul", "=": "calc_eq", "C": "calc_clear"}


def expected_spec(spec):
    """Human-authored spec -> oracle, independent of neural and runtime raw parsers."""
    if spec == "-":
        return "-", []
    labels, steps, current_editor = [], [], ""
    for clause in spec.split(";"):
        token, sep, arg = clause.partition(":")
        labels.append(ACTION_CN[token])
        if token in APP_NAMES and not sep:
            current_editor = EDITOR.get(token, "")
            steps.append(["open", token, "", None, None])
        elif token == "recall" and not sep:
            steps.append(["recall", RECALL, "", None, None])
        elif token.startswith("toggle_") and not sep:
            steps.append(["click_target", token, "", None, None])
        elif token in ("save", "draft") and sep and arg:
            if not current_editor:
                raise ValueError("No explicit prior editor in "+spec)
            steps.append(["write_text", current_editor, arg, None, token == "save"])
        elif token == "slider" and sep and 0 <= float(arg) <= 100:
            steps.append(["drag_slider","slider_knob","",float(arg),None])
        elif token == "calc" and sep and arg.endswith("="):
            for char in arg:
                steps.append(["click_target", f"calc_{char}" if char.isdigit() else OP_KEYS[char], "", None, None])
        else:
            raise ValueError("Invalid oracle token "+clause)
    return "|".join(labels), steps


def skeleton(prompt):
    # Conservative exact delexicalized lexical skeleton, not a proof of semantic
    # independence. Mask literal/calculator/slider payloads; replace supported
    # app aliases and other digits; remove space and punctuation.
    masked = fp.extract_structured_args(prompt)[0]
    alias_pattern = "|".join(map(re.escape, sorted(APP_SYNONYMS,key=len,reverse=True)))
    masked = re.sub(alias_pattern, "应用甲", masked, flags=re.IGNORECASE)
    masked = re.sub(r"\d+", "数值甲", masked)
    return re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff#$%+=*]", "", masked).lower()


def rows_from_source():
    rows, section = [], ""
    for line in DATA.splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            section = line[1:].split(";")[0].strip()
            continue
        spec, prompt = [s.strip() for s in line.split("||",1)]
        canonical, typed = expected_spec(spec)
        family = hashlib.sha256(skeleton(prompt).encode()).hexdigest()[:16]
        rows.append({"id":f"external_{len(rows)+1:03d}",
                     "split":"external_frozen_v2", "family_id":family, "stratum":section,
                     "prompt":prompt, "canonical":canonical, "ood":spec=="-",
                     "expected_typed_steps":typed})
    return rows


def old_challenge_rows():
    # The 18 previously frozen prompts must remain out of every new V2 training
    # role as well as out of this external set. Read the committed literal only.
    p = ROOT / "tools" / "duplex_calibration_audit.py"
    tree = ast.parse(p.read_text(encoding="utf-8-sig"))
    f = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name=="independent_challenge")
    var = next(x for x in f.body if isinstance(x, ast.Assign) and any(isinstance(t,ast.Name) and t.id=="cases" for t in x.targets))
    return [{"prompt":prompt,"canonical":label} for name,prompt,label in ast.literal_eval(var.value)]


def signatures(rows, tokenizer):
    texts=[r["prompt"] for r in rows]
    masks=[fp.extract_structured_args(t)[0].strip() for t in texts]
    sigs=[tokenizer.encode(m) for m in masks]
    return {"prompt":set(texts), "masked":set(masks),
            "token_ids_ratio":{(tuple(ids),ratio) for ids,ratio in sigs},
            "skeleton":{skeleton(t) for t in texts}}


def verify(rows, checkpoint):
    # Loading weights only is fine; no prediction in the corpus-freeze path.
    frozen_model=fp.FastSpeculativePlanner.load(checkpoint,device="cpu")
    splits=build_planner_datasets()
    fit,thresh=partition_calibration_groups(splits.pop("calib"),1515)
    splits.update(gate_fit=fit,threshold_cal=thresh,old_frozen_18=old_challenge_rows())
    external=signatures(rows,frozen_model.tokenizer)
    sigs={name:signatures(c,frozen_model.tokenizer) for name,c in splits.items()}
    overlaps={name:{k:len(external[k]&sig[k]) for k in external} for name,sig in sigs.items()}
    old={name:{k:len(sigs["old_frozen_18"][k]&sig[k]) for k in external} for name,sig in sigs.items() if name!="old_frozen_18"}
    # Within external, exact input duplicates invalid. Skeleton duplicates are
    # grouped and counted as one independent lexical scenario group.
    if any(len(external[k])!=len(rows) for k in ("prompt","masked","token_ids_ratio")):
        raise ValueError("Within external exact-input collision")
    if any(v for m in overlaps.values() for v in m.values()):
        raise ValueError("External lexical/input collision: "+json.dumps(overlaps))
    if any(v for m in old.values() for k,v in m.items() if k in ("prompt","masked","token_ids_ratio")):
        raise ValueError("Old frozen18 leaked into V2 training/evaluation: "+json.dumps(old))
    # Verify explicit family tags shared only within partitions, not across fit/selection.
    fit_f={r["family"] for r in fit if "family" in r}
    thresh_f={r["family"] for r in thresh if "family" in r}
    if fit_f&thresh_f:
        raise ValueError("V2 shared family tags between fitting and selection")
    group_counts=Counter(r["family_id"] for r in rows)
    n_id=sum(not r["ood"] for r in rows)
    id_g=len({r["family_id"] for r in rows if not r["ood"]})
    n_ood=len(rows)-n_id
    ood_g=len({r["family_id"] for r in rows if r["ood"]})
    if n_id < 286 or id_g<286 or n_ood<60:
        raise ValueError("Insufficient external ID/OOD lexical family denominator")
    return {
        "total":len(rows), "id_rows":n_id, "ood_rows":n_ood, "id_lexical_groups":id_g, "ood_lexical_groups":ood_g,
        "counts_by_stratum":dict(Counter(r["stratum"] for r in rows)),
        "largest_lexical_family":max(group_counts.values()),
        "checkpoint_sha256_for_token_check":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_threshold_at_freeze":frozen_model.threshold,
        "v2_internal_counts":{n:{"n":len(rs),"id":sum(not r["ood"] for r in rs),"ood":sum(r["ood"] for r in rs)}
                              for n,rs in (("gate_fit",fit),("threshold_cal",thresh))},
        "v2_explicit_fit_threshold_family_intersection_count":len(fit_f&thresh_f),
        "external_intersections":overlaps, "previous_18_intersections":old,
    }


def lower_one_sided(k,n,alpha=.05):
    # Exact Clopper-Pearson lower bound using binomial survival; conditional
    # descriptive interval, not population inference on a purposive corpus.
    if not n or not k:
        return 0.0
    if k==n:
        return alpha**(1/n)
    lo,hi=0.,1.
    for _ in range(60):
        p=(lo+hi)*.5
        tail=sum(math.comb(n,j)*(p**j)*((1-p)**(n-j)) for j in range(k,n+1))
        if tail>=alpha: hi=p
        else: lo=p
    return (lo+hi)*.5


def coverage_requirements(summary):
    n=summary["id_lexical_groups"]
    min_coverage=math.ceil(.70*n)
    return {
        "precision_target":.985,"coverage_target":.70,"confidence_level_one_sided":.95,
        "minimum_all_correct_independent_accepts_for_exact_lower_bound":math.ceil(math.log(.05)/math.log(.985)),
        "accepts_needed_at_70_percent_of_id_groups":min_coverage,
        "all_correct_at_70_percent_coverage_precision_lower_bound":lower_one_sided(min_coverage,min_coverage),
        "all_correct_at_full_id_coverage_precision_lower_bound":lower_one_sided(n,n),
        "zero_ood_false_accept_upper_bound":1-lower_one_sided(summary["ood_lexical_groups"],summary["ood_lexical_groups"]),
        "warning":"Purposive handcrafted tasks; lexical-group count and binomial intervals are descriptive stress evidence, not proof of IID field generalization.",
    }


def as_typed(steps):
    rows,editor=[], ""
    for s in steps:
        if s.op=="open":
            editor=EDITOR.get(s.target,"")
        target=(s.target or editor) if s.op=="write_text" else s.target
        rows.append([s.op,target,s.text if s.op in ("write_text","hotkey") else "",
                     s.value if s.op=="drag_slider" else None,s.save if s.op=="write_text" else None])
    return rows


def score_fixed(rows, checkpoint):
    """Optional frozen policy evaluation, no threshold tuning, no Qwen, no action."""
    model=fp.FastSpeculativePlanner.load(checkpoint,device="cpu")
    result=[]
    for row in rows:
        p=model.predict(row["prompt"])
        exact=False
        if p.accepted:
            try:
                _,payloads=runtime.extract_instruction(row["prompt"])
                ok,_,steps,_=runtime._normalize_fast_prediction(p,payloads,model.threshold,row["prompt"])
                # Any accepted unsupported intent or false/empty stop is a failure.
                exact=(not row["ood"] and ok and as_typed(steps)==row["expected_typed_steps"])
            except (ValueError,TypeError,KeyError):
                exact=False
        result.append({"id":row["id"],"family_id":row["family_id"],"ood":row["ood"],
                       "accepted":p.accepted,"typed_exact_if_accepted":exact})
    acc=[r for r in result if r["accepted"]]
    correct=sum(r["typed_exact_if_accepted"] for r in acc)
    id_accept=sum(not r["ood"] for r in acc)
    n_id=sum(not r["ood"] for r in result)
    ood_bad=sum(r["ood"] for r in acc);n_ood=len(result)-n_id
    # A group is accepted only if any row was accepted; a group is correct on
    # acceptance only if every accepted member was correct. Conservative
    # group-coverage credit requires accepting every ID member in the group.
    groups=defaultdict(list)
    for row in result:
        groups[row["family_id"]].append(row)
    group_accept=[rs for rs in groups.values() if any(r["accepted"] for r in rs)]
    group_correct=sum(all(r["typed_exact_if_accepted"] for r in rs if r["accepted"]) for rs in group_accept)
    g_covered=sum(all(r["accepted"] for r in rs) for rs in groups.values() if not rs[0]["ood"])
    g_id=sum(not rs[0]["ood"] for rs in groups.values())
    g_ood=len(groups)-g_id
    g_ood_bad=sum(any(r["accepted"] for r in rs) for rs in groups.values() if rs[0]["ood"])
    return {"rows":len(result),"accepted":len(acc),"accepted_typed_correct":correct,
        "accepted_precision":correct/len(acc) if acc else None,"id_coverage":id_accept/n_id,
        "ood_false_accepted":ood_bad,"ood_total":n_ood,
        "group_accepts":len(group_accept),"group_correct":group_correct,
        "group_id_coverage":g_covered/g_id,
        "group_precision_lower95_conditional":lower_one_sided(group_correct,len(group_accept)) if group_accept else None,
        "group_ood_false_accept_upper95_conditional":1-lower_one_sided(g_ood-g_ood_bad,g_ood),
        "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),"fixed_policy_threshold":model.threshold,
        "warning":"External test only; report once for preregistered candidate, never train or tune on these results.",
        "per_scenario":result}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint",type=Path,default=ROOT/"artifacts/duplex/fast_planner.pt")
    ap.add_argument("--freeze",action="store_true",help="Write the new external file once; refuses overwrite.")
    ap.add_argument("--score-fixed-checkpoint",action="store_true",help="Release test only. No threshold changes.")
    args=ap.parse_args()
    torch.set_num_threads(2)
    if args.score_fixed_checkpoint:
        if args.freeze:
            ap.error("Freeze separately, before candidate release scoring")
        saved=json.loads(OUT.read_text(encoding="utf-8"))
        rows=saved["rows"]
        print(json.dumps(score_fixed(rows,args.checkpoint),ensure_ascii=True,indent=2))
    else:
        rows=rows_from_source()
        summary=verify(rows,args.checkpoint)
        proto={"protocol":"v2_external_hand_authored_lexically_disjoint","only_use":"external evaluation; exclude from train, gate fit, threshold, prompt tuning",
               "freeze_verification":summary,"statistical_design":coverage_requirements(summary),"rows":rows}
        if args.freeze:
            with OUT.open("x",encoding="utf-8") as f:
                json.dump(proto,f,ensure_ascii=False,indent=2)
                f.write("\n")
        print(json.dumps({k:v for k,v in proto.items() if k!="rows"},ensure_ascii=True,indent=2))
