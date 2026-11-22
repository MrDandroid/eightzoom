import { useEffect, useRef, useState } from "react";
import { Icon } from "./Icons";
import type { Config } from "../types";

export function Dialog({
  title,
  close,
  children,
  wide = false,
}: {
  title: string;
  close: () => void;
  children: React.ReactNode;
  wide?: boolean;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
    return () => {
      ref.current?.close();
    };
  }, []);
  return (
    <dialog
      ref={ref}
      className={`dialog ${wide ? "wide-dialog" : ""}`}
      onCancel={(event) => {
        event.preventDefault();
        close();
      }}
      onClick={(event) => {
        if (event.target === ref.current) close();
      }}
    >
      <div className="dialog-content">
        <div className="dialog-heading">
          <h2>{title}</h2>
          <button className="icon-button" aria-label="关闭窗口" onClick={close}>
            <Icon name="close" />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  );
}
export function Settings({
  config,
  speed,
  advice,
  busy,
  close,
  apply,
  setSpeed,
  setAdvice,
}: {
  config: Config;
  speed: number;
  advice: boolean;
  busy: boolean;
  close: () => void;
  apply: (config: Config) => void;
  setSpeed: (speed: number) => void;
  setAdvice: (advice: boolean) => void;
}) {
  const [pool, setPool] = useState(config.pool);
  const [mode, setMode] = useState(config.stack_mode);
  return (
    <Dialog title="练习设置" close={close}>
      <div className="setting-field">
        <label htmlFor="opponent-pool">对手风格</label>
        <select
          id="opponent-pool"
          value={pool}
          onChange={(e) => setPool(e.target.value)}
        >
          <option value="mixed">混合玩家</option>
          <option value="tight">紧手玩家</option>
          <option value="loose">松手玩家</option>
          <option value="pressure">高压玩家</option>
          <option value="self-play">基础策略对手</option>
        </select>
      </div>
      <div className="setting-field">
        <label htmlFor="stack-mode">筹码配置</label>
        <select
          id="stack-mode"
          value={mode}
          onChange={(e) => setMode(e.target.value)}
        >
          <option value="mixed">对手混合筹码 · 50–300 BB</option>
          <option value="100">全部固定 · 100 BB</option>
        </select>
        <small>你每手重新以 100 BB 买入；会话盈亏按实际结算累计。</small>
      </div>
      <div className="setting-field">
        <label htmlFor="animation-speed">电脑行动节奏</label>
        <select
          id="animation-speed"
          value={speed}
          onChange={(e) => setSpeed(Number(e.target.value))}
        >
          <option value={900}>从容 · 900 ms</option>
          <option value={560}>标准 · 560 ms</option>
          <option value={180}>快速 · 180 ms</option>
        </select>
      </div>
      <label className="toggle-setting">
        <div>
          <strong>显示 Teacher 建议</strong>
          <span>仅在轮到你行动时显示，可自行决定是否采用。</span>
        </div>
        <input
          type="checkbox"
          checked={advice}
          onChange={(e) => setAdvice(e.target.checked)}
        />
      </label>
      <div className="rules-note">
        <strong>本地八人桌练习</strong>
        <p>
          小盲 1 · 大盲 2 · UTG 活 Straddle 4 · 无 Ante。抽水 5%，封顶 5
          BB，翻前结束免抽水。
        </p>
        <p>
          对手采用现有练习策略。新版 Blueprint
          尚未通过牌力验收，此处使用现有练习 AI。
        </p>
      </div>
      <div className="dialog-actions">
        <button className="secondary" onClick={close}>
          返回牌桌
        </button>
        <button
          className="primary"
          disabled={busy}
          onClick={() => apply({ pool, stack_mode: mode })}
        >
          开始新练习
        </button>
      </div>
      <p className="dialog-footnote">
        开始新练习将重置当前牌局、手数与盈亏；可先导出手牌记录。
      </p>
    </Dialog>
  );
}
export function Help({ close }: { close: () => void }) {
  return (
    <Dialog title="快速桌怎么玩" close={close}>
      <div className="help-content">
        <p>
          你坐在牌桌下方，其余七个座位由电脑控制。牌局采用八人桌 1 / 2 / 4 活
          Straddle 规则。
        </p>
        <h3>弃牌，不用等</h3>
        <p>
          点击「快速弃牌 ·
          换桌」，立即放弃当前手牌并进入一张新桌。已经支付的盲注、Straddle
          和下注会记入本手结算。
        </p>
        <h3>选择你的动作</h3>
        <p>
          轮到你时，可弃牌、过牌、跟注或加注。加注金额是「本街投入总额」。滑杆与快捷尺寸都遵守引擎给出的合法上下限。
        </p>
        <h3>记录与复盘</h3>
        <p>
          点击右侧已完成的手牌可查看行动过程，也可导出本次记录。显示单位可在顶部切换筹码
          / BB。每手重新买入，累计盈亏按实际结果记录。
        </p>
        <div className="shortcuts">
          <span>
            <kbd>F</kbd>弃牌
          </span>
          <span>
            <kbd>C</kbd>过牌 / 跟注
          </span>
          <span>
            <kbd>R</kbd>输入加注额
          </span>
        </div>
        <p className="dialog-footnote">
          这是本机离线练习，不连接真实游戏平台。少量练习输赢不能衡量长期牌力。
        </p>
      </div>
    </Dialog>
  );
}
