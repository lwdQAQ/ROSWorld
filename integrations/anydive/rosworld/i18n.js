const chinese = {
  'Probe move exceeded 8 cm. Replanning…': '探针位移超过 8 厘米，正在重新规划…',
  'Probe displacement exceeds 8 cm.': '探针位移超过 8 厘米。',
  'Rounded displacement exceeds 8 cm.': '取整后的探针位移超过 8 厘米。',
  'Interruption': '打断',
  'Session timeline': '会话时间轴',
  'Seconds before latest event · China time': '相对最新事件 · 秒 · 中国时间',
  'Instructions & stops': '指令与打断',
  'Model actions': '模型动作',
  'Results': '回执',
  'Arm close-up': '机械臂近景',
  'Left wrist': '左腕相机',
  'Probe camera': '探针相机',
  'Right index camera': '右手食指相机',
  'Relative probe move': '探针相对位移',

  'Live robot control': '实时机器人控制',
  'Decision model': '决策模型',
  'Observed frame rate': '实测画面帧率',
  'Last model request': '最近一次决策耗时',
  'Requests during motion': '运动中发起的请求',
  'Live cameras': '实时相机',
  'Camera layout': '视图布局',
  'Four views': '四视图',
  'Workspace': '工作台',
  'Current task': '当前任务',
  'Instruction': '指令',
  'No active instruction': '等待指令',
  'Latest model action': '最新动作',
  'Latest result': '最新回执',
  'No action yet': '暂无动作',
  'No result yet': '暂无回执',
  'No session events yet': '暂无会话事件',
  'Robot controls': '机器人控制',
  'Decision ready': '动作已就绪',
  'Thinking during motion': '运动中并行推理',
  'Camera feed disconnected': '相机画面已断开',

  "Ready": "已就绪",
  "Instruction received": "已收到指令",
  "Stopped": "已停止",
  "Starting ROSWorld…": "正在启动仿真…",
  "reached": "已到达",
  "stopped": "已停止",
  "executed": "已执行",
  "Some keys are still pressed after reset.": "归位后仍有按键处于按下状态",
  "Keyboard reset failed.": "键盘未能回到初始位置和朝向",
  "Mouse reset failed.": "鼠标未能回到初始位置",
  "Provide relative probe offsets for x, y and z.": "请提供探针的 x、y、z 三轴相对位移",
  "Probe displacement exceeds 8 cm.": "末端相对位移超过 8 厘米",
  "Rounded displacement exceeds 8 cm.": "取整后位移超过 8 厘米",
  "Token limit reached before the action was complete.": "模型输出达到长度上限，未收到完整动作，本次未执行",
  "The response ended before the action was complete.": "模型流结束时没有完整动作，本次未执行",
  "Cancelled the remaining actions for the previous task.": "已取消旧任务的后续动作",
  "Stop requested.": "已收到停止动作请求",
  "Resetting…": "正在归位",
  "Resetting the keyboard, mouse and both arms.": "手动归位键鼠和双臂",
  "Resetting the keyboard, mouse and hands.": "手动归位键鼠和灵巧手",
  "Resetting the keyboard, mouse and probe.": "手动归位键鼠和探针",
  "Reset in progress. Try again shortly.": "键鼠正在归位，请稍后再试",
  "Invalid instruction.": "指令格式错误",
  "Voice is unavailable or already in use.": "语音不可用或已有语音会话",
  "Reset failed": "归位失败",
  "Reset complete": "归位完成",
  "Unexpected dual-arm receipt.": "未知双臂回执",
  "Unexpected hand receipt.": "未知灵巧手回执",
  "Paused: missing displacement measurement.": "非位移回执，已暂停",
  "Observing the result…": "正在观察动作后的画面",
  "Action limit reached": "已达到动作上限",
  "The screen changed. Reassessing…": "屏幕已变化，正在重新判断",
  "Paused because the view keeps changing.": "界面持续变化，已暂停",
  "Waiting for the model…": "等待模型回复",
  "Model request timed out": "模型请求超时",
  "Adjusted the remaining motion to the current pose.": "已按最新位姿修正剩余动作",
  "Realtime transcription failed.": "实时转写请求失败",
  "Listening…": "正在听…",
  "Transcribing…": "正在转写…",
  "Transcription failed. Continuing the current task.": "语音转写失败，当前任务不变",
  "No speech detected. Still listening…": "转写为空，仍在听",
  "Realtime disconnected. Restart voice input.": "实时连接中断，请重新开启语音",
  "Listening. Speak when ready.": "正在听，随时可以说话",
  "Voice session expired. Restart voice input.": "语音会话超时，请重新开启",
  "Wait for the motion to finish before resetting.": "动作尚未结束，请稍后归位",
  "Finishing the previous motion. Try again shortly.": "上一个动作仍在释放，请稍后重试",
  "Unknown action or displacement out of range.": "未知动作或相对位移越界",
  "Could not read ANYDIVE_KEY_FILE.": "无法读取 ANYDIVE_KEY_FILE 指定的密钥文件",
  "Set OPENAI_API_KEY or ANYDIVE_KEY_FILE to a valid key.": "请通过 OPENAI_API_KEY 或 ANYDIVE_KEY_FILE 提供有效密钥",
  "Stopped because the model response was incomplete.": "模型响应未完整结束，已停止",
  "Robot and peripherals reset. Cursor centered.": "机械臂和键鼠已归位，光标已居中",
  'ROSWorld · Live robot control': 'ROSWorld · 四视角实时控制',
  'Interface language': '界面语言',
  'Waiting for simulation…': '等待仿真就绪…',
  'Session history': '会话记录',
  'China time · Last 150 events': '中国时间 · 最近 150 条',
  'Clear context': '清空上下文',
  'Stop the task and voice input, then clear history and model context': '停止当前任务和语音，清除会话记录与模型上下文',
  'Instructions, actions and results appear here.': '语音和文字指令、动作及执行结果会显示在这里。',
  'Robot instruction': '控制指令',
  'Try “Close the current window”': '例如：把当前窗口关掉',
  'Send': '发送', 'Start voice': '开始语音', 'Stop voice': '停止语音',
  'Speech recognition language': '语音识别语言',
  'Reset devices': '键鼠归位', 'Stop motion': '停止动作',
  'Pause and reset the robot, keyboard and mouse. Keep desktop windows open.': '暂停任务，机械臂和键鼠归位，保留桌面窗口。',
  'Connecting to voice service…': '正在连接语音服务…',
  'You': '你', 'Model': '模型', 'Result': '执行回执', 'Error': '错误', 'System': '系统',
  'Reset requested. Desktop windows stay open.': '已请求归位，保留当前桌面。',
  'Context cleared. Send a new instruction.': '上下文已清空，请发送新指令。',
  'Session cleared. Restart voice input when ready.': '会话已清空。如需语音，请重新开启麦克风。',
  'Clear failed': '清空失败', 'Send failed': '发送失败',
  'Controller restarted. Restart voice input when ready.': '控制服务已重启。如需语音请重新开启麦克风。',
  'Controller disconnected': '控制服务未连接',
  'Franka probe': 'Franka 探针', 'Dual ARX-X5': '双臂 ARX-X5',
  'Dual Franka with Inspire hands': '双臂 Franka + Inspire 灵巧手',
  'Four synchronized views': '同步四视图',
  'Workspace, head, left wrist, right wrist': '左上工作台、右上头部、左下左腕、右下右腕',
  'Workspace, top, probe, side': '左上全景、右上俯视、左下探针、右下侧视',
  'Workspace, top, right index finger, side': '左上全景、右上俯视、左下右手食指、右下侧视',
  'Type or speak a new instruction to change the task. Select Stop motion to interrupt.': '输入文字或开启语音，随时发送新指令改口，或点击「停止动作」。',
  'Voice transcripts and the camera grid go directly to {model}.': '语音转写原文和四宫格画面直接发送给 {model}。',
  'Local model · Browser speech recognition': '本地模型 · 语音由浏览器转写',
  'Speech recognition': '语音识别',
  'Voice setup failed. Refresh the page to retry.': '无法初始化语音，请刷新页面重试。',
  'Voice input off': '语音已关闭', 'Opening microphone…': '正在打开麦克风…',
  'This browser needs 24 kHz audio support.': '浏览器需要支持 24 kHz 音频。',
  'Connecting to Realtime…': '正在连接 Realtime…', 'Microphone disconnected': '麦克风已断开',
  'Voice disconnected. Restart voice input.': '语音已断开，请重新开启。',
  'Voice connection failed. Check the service and other tabs.': '语音连接失败，请检查服务或其他浏览器标签页。',
  'Voice input stopped because audio was backing up.': '音频积压，语音已关闭。',
  'Could not start voice input': '无法启动语音',
  'Model error': '模型错误', 'Decision request failed': '决策模型请求失败',
  'Realtime connection failed': 'Realtime 连接失败',
  'Measured probe displacement': '探针实测位移', 'Move probe': '移动探针'
};

const locale = document.querySelector('#locale');
try { locale.value = localStorage.getItem('rosworld.locale') === 'zh-CN' ? 'zh-CN' : 'en'; } catch {}

function t(text) {
  if (locale.value === 'en') return text;
  if (Object.hasOwn(chinese, text)) return chinese[text];
  const split = text.indexOf(': ');
  if (split > 0 && Object.hasOwn(chinese, text.slice(0, split))) {
    return chinese[text.slice(0, split)] + '：' + t(text.slice(split + 2));
  }
  return text;
}

function display(element, text, literal = false) {
  if (literal) delete element.dataset.message;
  else element.dataset.message = text;
  element.textContent = literal ? text : t(text);
}

function localize() {
  document.documentElement.lang = locale.value;
  document.querySelectorAll('[data-message]').forEach(el => { el.textContent = t(el.dataset.message); });
  for (const attr of ['placeholder', 'title', 'aria-label']) {
    document.querySelectorAll(`[${attr}]`).forEach(el => {
      const key = `data-source-${attr}`;
      if (!el.hasAttribute(key)) el.setAttribute(key, el.getAttribute(attr));
      el.setAttribute(attr, t(el.getAttribute(key)));
    });
  }
}

export { display, locale, localize, t };
