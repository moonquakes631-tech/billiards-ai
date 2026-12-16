from base64 import b64decode, b64encode
from hashlib import sha256
from math import ceil
from pathlib import Path
from uuid import uuid4
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from cue_analysis import MIN_TRACKED_FRACTION, MIN_TRACKED_FRAMES, ROOT, analyse, inspect, read_frame
from cue_contact import suggest_contact
from face_analysis import FACE_MODEL, FaceSelection, chin_summary, ready as face_ready
from scoring import RUBRIC_VERSION, score_front


# Frame numbers here are zero-based source indices. The UI shows one-based frames.
SAMPLES = {
    "A003.mp4": (286, 278, [(549, 887), (551, 933)], 25),
    "A004.mp4": (124, 115, [(538, 842), (535, 880)], 25),
    "A007.mp4": (358, 344, [(508, 866), (517, 914)], 25),
    "微信正面.mp4": (179, 174, [(377, 684), (376, 731)], 18),
}
FRONT_VIDEOS = ROOT.parent / "台球正面视频"
VIDEO_TYPES = ("mp4", "mov", "m4v", "avi", "mkv")

st.set_page_config(page_title="台球 · 单杆动作分析", layout="wide")
st.html("""
<style>
    .block-container { max-width: 1160px; padding-top: 2.4rem; padding-bottom: 3rem; }
    [data-testid="stHeadingWithActionElements"] h1 { letter-spacing: -.04em; }
    [data-testid="stMetric"] { padding: .8rem 1rem; border: 1px solid #d5e1da;
                              border-radius: 12px; background: #f0f7f2; }
    [data-testid="stMetricValue"] { color: #144c3b; }
    .cue-speed { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
    .cue-speed span { margin-right: 3px; font-size: .86rem; color: #38564a; }
    .cue-replay-controls { display: grid; gap: 8px; }
    .cue-replay-actions { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
    .cue-replay-actions button { font: inherit; font-size: .84rem; padding: 5px 8px;
                                 border: 1px solid #c3d5cb; border-radius: 6px;
                                 color: #244437; background: #fbfcfa; cursor: pointer; }
    .cue-replay-actions button:hover:enabled { border-color: #18785a; background: #e4f3eb; }
    .cue-replay-actions button:disabled { opacity: .45; cursor: default; }
    .cue-replay-actions button[data-step="contact"] { border-color: #18785a; background: #e4f3eb; }
    .cue-replay-actions input[type=range] { min-width: 80px; flex: 1; accent-color: #18785a; }
    .cue-replay-actions[hidden] { display: none; }
    .cue-replay-panning { cursor: grab; touch-action: none; }
    .cue-replay-panning:active { cursor: grabbing; }
    .cue-speed button { font: inherit; font-size: .84rem; cursor: pointer; padding: 4px 8px;
                        border: 1px solid #c3d5cb; border-radius: 6px; background: #fbfcfa; color: #244437; }
    .cue-speed button[aria-pressed="true"] { background: #e4f3eb; border-color: #18785a;
                                           color: #145640; font-weight: 600; }
</style>
""")
st.title("台球单杆动作分析")
st.caption("正面分析与试行评分：球杆运杆直线、下巴与杆轴对齐。")

frame_view = st.components.v2.component(
    "cue-frame-view",
    html="""
        <div class="viewer">
          <canvas aria-label="当前视频帧。点击杆身中线上的两点。"></canvas>
          <div class="view-tools">
            <button type="button" data-center>放大杆身</button>
            <button type="button" data-zoom-out>缩小画面</button>
            <button type="button" data-zoom-in>放大画面</button>
            <button type="button" data-reset>恢复全图</button>
            <button type="button" data-undo>撤销上一个点</button>
            <button type="button" data-confirm>确认杆身</button>
          </div>
          <div class="pick-hint" data-hint role="status"></div>
        </div>
    """,
    css="""
        .viewer { background: #14251f; border-radius: 12px; overflow: hidden; padding: 10px; }
        canvas { display: block; max-width: 100%; max-height: 520px; margin: 0 auto;
                 cursor: crosshair; border-radius: 5px; }
        canvas.is-zoomed { touch-action: none; }
        canvas.is-zoomed:active { cursor: grabbing; }
        .view-tools { display: flex; flex-wrap: wrap; align-items: center;
                      justify-content: center; gap: 8px; margin-top: 8px; }
        button { font: inherit; font-size: .82rem; padding: 5px 9px; cursor: pointer;
                 border-radius: 6px; border: 1px solid #537266; color: #effaf4;
                 background: #263e34; }
        button:hover, button:focus-visible { background: #365547; }
        button[data-confirm] { color: #122d22; background: #92e6bc; border-color: #92e6bc; font-weight: 600; }
        button[data-confirm]:hover:enabled { background: #b1f1cf; }
        button:disabled { opacity: .48; cursor: default; }
        .pick-hint { color: #dbf1e5; font-size: .84rem; text-align: center; margin: 8px 0 2px; }
    """,
    js=(ROOT / "frame_picker.js").read_text(encoding="utf-8"),
)


replay_sync = st.components.v2.component(
    "cue-replay-sync",
    html="""
        <div class="replay-toolbar">
          <div class="playback-time" data-playback-time>正在同步回放时间…</div>
          <div class="chart-actions" role="group" aria-label="曲线缩放">
            <button type="button" data-zoom="in">＋ 放大</button>
            <button type="button" data-zoom="out">－ 缩小</button>
            <button type="button" data-zoom="reset">恢复全图</button>
          </div>
        </div>
    """,
    css="""
        .replay-toolbar { display: flex; flex-wrap: wrap; justify-content: space-between;
                          align-items: center; gap: 8px; }
        .chart-actions { display: flex; flex-wrap: wrap; gap: 6px; }
        .chart-actions button { font: inherit; font-size: .84rem; cursor: pointer; padding: 4px 8px;
                                border: 1px solid #c3d5cb; border-radius: 6px;
                                background: #fbfcfa; color: #244437; }
        .chart-actions button:hover { background: #e4f3eb; border-color: #18785a; }
        .playback-time { display: inline-block; padding: 4px 9px; border-radius: 6px;
                         background: #eaf2ff; color: #1c559a; font-size: .88rem;
                         font-variant-numeric: tabular-nums; }
    """,
    js=(ROOT / "replay_zoom.js").read_text(encoding="utf-8")
       + "\n" + (ROOT / "replay_sync.js").read_text(encoding="utf-8"),
)

@st.cache_data(max_entries=12, show_spinner=False)
def video_info(path):
    return inspect(path)


@st.cache_data(max_entries=24, show_spinner=False)
def preview(path, index):
    image = read_frame(path, index)
    height, width = image.shape[:2]
    if max(height, width) > 1440:
        scale = 1440 / max(height, width)
        image = cv2.resize(image, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("无法生成该帧的预览。")
    return b64encode(encoded).decode("ascii")


def select_video():
    mode, selection = st.columns([1, 2])
    with mode:
        source = st.radio("视频来源", ["试拍样例", "正面素材", "本地上传"], horizontal=True)
    with selection:
        if source == "试拍样例":
            name = st.selectbox("选择试拍视频", list(SAMPLES))
            return ROOT / "samples" / name, SAMPLES[name]
        if source == "正面素材":
            paths = sorted(
                (path.relative_to(FRONT_VIDEOS).as_posix() for path in FRONT_VIDEOS.rglob("*")
                 if path.suffix[1:].lower() in VIDEO_TYPES and path.is_file()),
                key=str.casefold,
            )
            if not paths:
                st.info("将视频放入项目旁的「台球正面视频」文件夹，然后刷新页面。")
                return None, None
            name = st.selectbox("选择正面视频", paths)
            return FRONT_VIDEOS / name, None
        uploaded = st.file_uploader("上传一段单杆视频", type=VIDEO_TYPES)
    if uploaded is None:
        return None, None
    buffer = uploaded.getbuffer()
    if "uploads" not in st.session_state:
        st.session_state.uploads = TemporaryDirectory(prefix=".cue-uploads-", dir=ROOT)
    path = (Path(st.session_state.uploads.name)
            / (sha256(buffer).hexdigest() + Path(uploaded.name).suffix.lower()))
    if not path.exists():
        path.write_bytes(buffer)
        previous = st.session_state.get("upload_path")
        if previous and previous != path:
            previous.unlink(missing_ok=True)
    st.session_state.upload_path = path
    return path, None


def initialize(path, preset, video):
    state = st.session_state
    if state.get("current_path") == str(path):
        return
    suggested, seed, points, search = preset or (len(video.times) // 2, None, [], 24)
    state.update(current_path=str(path), frame_number=min(len(video.times), suggested + 1),
                 frame_slider=min(len(video.times), suggested + 1), contact=None,
                 seed_frame=seed, seed_points=points, search=search, revision=0, report=None,
                 contact_candidate=None, preview_jump=None, player_pick=None)
    state.picker_key = uuid4().hex


def frame_controls(video):
    state = st.session_state
    limit = len(video.times)

    def set_number(value):
        state.frame_number = state.frame_slider = max(1, min(limit, int(value)))

    left, prev, jump, next_, right = st.columns([1, 1, 2, 1, 1], vertical_alignment="bottom")
    for column, delta, label in ((left, -10, "−10"), (prev, -1, "−1"),
                                 (next_, 1, "+1"), (right, 10, "+10")):
        column.button(label, on_click=lambda step=delta: set_number(state.frame_number + step),
                      width="stretch")
    jump.number_input("帧号", 1, limit, step=1, key="frame_number",
                      on_change=lambda: set_number(state.frame_number), label_visibility="collapsed")
    st.slider("逐帧浏览", 1, limit, key="frame_slider",
              on_change=lambda: set_number(state.frame_slider), label_visibility="collapsed")
    return state.frame_number - 1


def mark_shaft(path, video, index, pick_player=False):
    state = st.session_state
    points = state.seed_points if state.seed_frame == index else []
    focus = np.mean(state.seed_points, axis=0).tolist() if state.seed_points else None
    result = frame_view(
        key=f"preview-{state.picker_key}",
        data={"jpeg": preview(path, index), "frame": index, "width": video.width,
              "height": video.height, "points": points, "focus": focus, "revision": state.revision,
               "minSpan": 16, "viewer": state.picker_key, "pickPlayer": pick_player,
               "player": state.player_pick[1] if state.player_pick and state.player_pick[0] == index else None},
        on_segment_change=lambda: None,
        on_player_change=lambda: None,
    )
    player = result.get("player")
    if pick_player and player and player.get("frame") == index:
        point = np.asarray(player.get("point"), dtype=float)
        if (point.shape == (2,) and np.isfinite(point).all()
                and (point >= 0).all() and (point < [video.width, video.height]).all()):
            state.player_pick = (index, tuple(point.tolist()))
            st.rerun()
    mark = result.get("segment")
    if mark and mark.get("frame") == index:
        points = np.asarray(mark.get("points"), dtype=float)
        if (points.shape == (2, 2) and np.isfinite(points).all()
                and (points >= 0).all() and (points < [video.width, video.height]).all()
                and np.linalg.norm(points[1] - points[0]) >= 16):
            state.seed_frame = index
            state.seed_points = points.tolist()
            state.contact_candidate = None
            state.revision += 1
            st.rerun()
        else:
            st.warning("两点至少相隔 16 个原画面像素。可以先放大杆身，再选一段更长的中线。")


def fmt(value):
    return f"{value:.2f} px" if value is not None else "无法评价"


def results_view(report):
    data, metrics, (fps, slots), clip = report
    st.subheader("分析结果")
    chin_distance, chin_frames, chin_total = chin_summary(data) if 'chin_to_cue_px' in data else (None, 0, 0)
    ball_diameter = data.attrs.get('ball_diameter_px')
    score = score_front(metrics['before'][0], chin_distance, ball_diameter)
    st.subheader("正面动作评分 · 试行")
    if score.total is None:
        st.metric("综合分", "暂不可评分")
        reasons = []
        if metrics['before'][0] is None:
            reasons.append("运杆轨迹有效帧不足")
        if chin_distance is None:
            reasons.append("下巴与杆轴同时有效帧不足")
        if ball_diameter is None:
            reasons.append("球径无法稳定估计")
        st.info("、".join(reasons) + "。请检查标记/回放后重试；缺失项不会按 0 分计算。")
    else:
        st.metric("综合分（满分 100）", f"{score.total:.0f}")
    stroke_card, chin_card = st.columns(2)
    stroke_card.metric("运杆直线", f"{score.stroke_points}/5" if score.stroke_points is not None else "暂不可评")
    stroke_card.caption(f"横摆约 {score.stroke_ratio:.2f} 个球径 · 权重 80%"
                        if score.stroke_ratio is not None else "需要有效的击球前杆身轨迹")
    chin_card.metric("下巴对杆轴", f"{score.chin_points}/5" if score.chin_points is not None else "暂不可评")
    chin_card.caption(f"偏离约 {score.chin_ratio:.2f} 个球径 · 权重 20%"
                      if score.chin_ratio is not None else "需要有效的下巴和杆轴测量")
    ball_frames, ball_samples = data.attrs.get('ball_diameter_frames', (0, 9))
    st.caption(f"规则 {RUBRIC_VERSION} · 暂定分档，尚未用教练评分校准；球径 {ball_diameter:.1f} px（候选帧 {ball_frames}/{ball_samples}）。"
               if ball_diameter is not None else f"规则 {RUBRIC_VERSION} · 球径估计不可靠，本次不出分。")
    with st.expander("试行分档（待教练核对）"):
        st.table([
            {"分数": "5", "运杆横摆 / 球径": "≤0.05", "下巴离杆轴 / 球径": "≤0.10"},
            {"分数": "4", "运杆横摆 / 球径": ">0.05–0.10", "下巴离杆轴 / 球径": ">0.10–0.20"},
            {"分数": "3", "运杆横摆 / 球径": ">0.10–0.20", "下巴离杆轴 / 球径": ">0.20–0.35"},
            {"分数": "2", "运杆横摆 / 球径": ">0.20–0.35", "下巴离杆轴 / 球径": ">0.35–0.50"},
            {"分数": "1", "运杆横摆 / 球径": ">0.35–0.50", "下巴离杆轴 / 球径": ">0.50–0.75"},
            {"分数": "0", "运杆横摆 / 球径": ">0.50", "下巴离杆轴 / 球径": ">0.75"},
        ])
        st.caption("综合分 = 运杆 0–5 分 × 16 + 下巴 0–5 分 × 4。边界含于较高分档。" )

    with st.expander("查看原始像素测量与跟踪覆盖率"):
        st.caption("像素是内部测量量；上方试行分数按球径归一化。击球后偏移目前只作诊断，不计入这两项正面评分。")
        before, after = st.columns(2)
        for card, key, label, meaning in (
            (before, "before", "击球前横摆", "击球前杆身横向位置的第 95 百分位减第 5 百分位。"),
            (after, "after", "击球后跟进偏移", "击球后杆身偏离击球前参考线的绝对距离，第 95 百分位。"),
        ):
            value, tracked, total = metrics[key]
            card.metric(label, fmt(value), help=meaning)
            card.caption(f"有效跟踪 {tracked}/{total} 帧（{tracked / total:.0%}）"
                         if total else "视频在该阶段没有帧")
            if value is None and total:
                required = max(MIN_TRACKED_FRAMES[key], ceil(total * MIN_TRACKED_FRACTION))
                if tracked < required:
                    card.caption(f"本时窗至少需要 {required} 帧有效跟踪，当前不足。")
                elif key == "after":
                    card.caption("击球前有效跟踪不足，未能建立偏移参考线。")
        if any(item[0] is None for item in metrics.values()):
            st.warning("跟踪不足不代表动作不好；请检查回放，或重选击球前后都清晰的杆身。")
    if 'chin_to_cue_px' in data:
        if data.attrs.get('face_warning'):
            st.warning(data.attrs['face_warning'])
        elif not FACE_MODEL.is_file():
            st.info("未安装面部模型。运行 setup_pose.ps1 可补装。")

    replay, trace = st.columns([1, 2])
    with replay.container(key="cue-replay-media"):
        st.write("**杆身回放**")
        st.html("""
            <div class="cue-speed" role="group" aria-label="播放速度">
              <span>播放速度</span>
              <button type="button" data-play-rate="0.25" aria-pressed="false">0.25×</button>
              <button type="button" data-play-rate="0.5" aria-pressed="false">0.5×</button>
              <button type="button" data-play-rate="0.75" aria-pressed="false">0.75×</button>
              <button type="button" data-play-rate="1" aria-pressed="true">1×</button>
            </div>
        """)
        st.video(clip, format="video/mp4")
        st.html("""
            <div class="cue-replay-controls">
              <div class="cue-replay-actions" role="group" aria-label="逐帧检查">
                <button type="button" data-step="previous" disabled>上一帧</button>
                <button type="button" data-step="next" disabled>下一帧</button>
                <button type="button" data-step="contact" disabled>跳到触球帧</button>
              </div>
              <div class="cue-replay-actions" role="group" aria-label="回放画面缩放">
                <button type="button" data-view="out" disabled>缩小画面</button>
                <button type="button" data-view="in">放大画面</button>
                <button type="button" data-view="reset" disabled>恢复原图</button>
                <output data-zoom-level>1×</output>
              </div>
              <div class="cue-replay-actions" data-zoom-playback hidden>
                <button type="button" data-zoom-play>播放</button>
                <input data-zoom-progress type="range" min="0" max="1" value="0" step="1" aria-label="回放帧位置">
              </div>
            </div>
        """)
        st.caption("滚轮以光标为中心缩放，放大后可拖动画面。青色是杆身，橙点是下巴，橙线为下巴到杆轴的距离。眼角仅辅助定位面部，不参与评分。")
    with trace.container(key="cue-replay-plot"):
        st.write("**横向偏移随时间变化**")
        replay_sync(key="replay-clock", data={
            "fps": fps, "slots": slots.tolist(), "times": data.time_s.tolist(),
            "offsets": [float(value) if np.isfinite(value) else None for value in data.offset_px],
            "firstFrame": int(data.frame.iloc[0]),
        })
        fig = go.Figure()
        for name, label, color in (("before", "击球前", "#157c61"), ("after", "击球后", "#b66b20")):
            subset = data[data.phase == name]
            fig.add_scatter(x=subset.time_s, y=subset.offset_px, customdata=subset.frame.tolist(),
                            mode="lines+markers", name=label, line={"color": color, "width": 2},
                            marker={"size": 4}, connectgaps=False,
                            hovertemplate="第 %{customdata} 帧<br>%{x:+.3f} s<br>%{y:+.2f} px<extra></extra>")
        contact = data[data.phase == "contact"].dropna(subset=["offset_px"])
        if not contact.empty:
            fig.add_scatter(x=contact.time_s, y=contact.offset_px, name="触球帧",
                            customdata=contact.frame.tolist(),
                            mode="markers", marker={"color": "#596b65", "size": 8})
        fig.add_hline(y=0, line_dash="dot", line_color="#91a39b")
        fig.add_vline(x=0, line_dash="dash", line_color="#64756e")
        fig.update_layout(height=380, margin={"l": 16, "r": 16, "t": 20, "b": 20},
                          xaxis_title="相对触球时间（s）", yaxis_title="相对参考位置（px）",
                          legend={"orientation": "h", "y": 1.12}, dragmode="zoom", clickmode="none")
        if not data.empty:
            fig.update_xaxes(range=[min(-.05, float(data.time_s.min())),
                                    max(.05, float(data.time_s.max()))])
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "doubleClick": False})
        st.caption("蓝线跟随播放。单击绘图区按横轴时间定位并暂停，拖框可放大。0 s 是触球帧，曲线断点表示该帧缺少可靠测量。")

    video_download, csv_download = st.columns(2)
    video_download.download_button("下载标注回放 MP4", clip, "cue-replay.mp4", "video/mp4",
                                   on_click="ignore", width="stretch")
    csv_download.download_button(
        "下载逐帧数据 CSV", data.to_csv(index=False, float_format="%.4f").encode("utf-8-sig"),
        "cue-track.csv", "text/csv", on_click="ignore", width="stretch",
    )
    with st.expander("指标怎么算"):
        st.write(
            "以击球前有效帧的交点中位位置为参考。击球前横摆是横向位移的第 95 百分位与第 5 百分位之差。"
            "击球后跟进偏移是相对参考位置的绝对偏移的第 95 百分位。"
            "正值沿测量线朝画面右侧，水平杆身时朝画面上方。"
            "分项至少需要 60% 的有效帧，击球前至少 5 帧，击球后至少 3 帧。"
        )


def main():
    path, preset = select_video()
    if path is None:
        return
    try:
        video = video_info(path)
    except (ValueError, OSError) as error:
        st.error(f"无法读取视频。{error}")
        return
    initialize(path, preset, video)
    state = st.session_state
    if state.preview_jump is not None:
        state.frame_number = state.frame_slider = state.preview_jump
        state.preview_jump = None
    st.caption(f"{video.width} × {video.height} · {video.fps:.2f} fps · "
               f"{len(video.times)} 帧 · {video.timing}")

    available = face_ready()
    use_face = st.checkbox("分析下巴与头部对齐", disabled=not available, key=f"face-{state.picker_key}")
    if not available:
        st.caption("面部识别未安装；可在项目目录运行 setup_pose.ps1，原有球杆分析不受影响。")
    face_selection = None
    pick_player = False
    if use_face:
        pick_player = st.toggle("切换到选球员模式", key=f"pick-player-{state.picker_key}",
                                help="在靠近击球且脸部清楚的一帧点球员脸部中央；关闭后恢复杆身标记。")
        if state.player_pick:
            face_selection = FaceSelection(*state.player_pick)
            st.caption(f"球员标记在第 {face_selection.frame + 1} 帧。")
        else:
            st.info("打开选球员模式，在击球附近的一帧点目标球员的脸部中央。")

    viewer, controls = st.columns([3, 2], gap="large")
    with viewer:
        st.subheader("检查视频帧")
        index = frame_controls(video)
        st.caption(f"第 {index + 1} 帧 · {video.times[index]:.3f} s")
        try:
            mark_shaft(path, video, index, pick_player)
        except ValueError as error:
            st.error(str(error))
    with controls:
        st.subheader("触球与杆身")
        st.write("把母球最后一帧静止画面记为 0 s。确认时看下一帧母球是否开始移动。")
        if st.button("自动找触球帧", disabled=state.seed_frame is None, width="stretch"):
            try:
                with st.spinner("正在沿球杆方向寻找母球并检查它何时开始移动…"):
                    candidate = suggest_contact(path, video, state.seed_frame, state.seed_points)
            except (ValueError, OSError, cv2.error) as error:
                st.warning(str(error))
            else:
                state.contact_candidate = candidate
                state.preview_jump = candidate + 1
                st.rerun()
        if state.seed_frame is None:
            st.caption("先点两点并确认杆身，程序才能沿杆身方向找母球。")
        if state.contact_candidate is not None:
            candidate = state.contact_candidate
            st.info(f"自动建议：第 {candidate + 1} 帧。程序估计母球在第 {candidate + 2} 帧开始移动。"
                    "可以在左侧前后调几帧，再确认当前帧。")
            if st.button("忽略候选"):
                state.contact_candidate = None
                st.rerun()
        if st.checkbox("并排核对当前帧和下一帧", key=f"contact-check-{state.picker_key}"):
            if index + 1 >= len(video.times):
                st.caption("当前已是最后一帧，请向前调整。")
            else:
                try:
                    images = [b64decode(preview(path, number)) for number in (index, index + 1)]
                except (ValueError, cv2.error) as error:
                    st.warning(f"无法生成对照预览：{error}")
                else:
                    for column, image, number in zip(st.columns(2), images, (index, index + 1)):
                        column.image(image, caption=f"第 {number + 1} 帧 · {video.times[number]:.3f} s",
                                     width="stretch")
                    st.caption("用左侧 ±1 移动当前帧，直到左图母球仍静止、右图刚开始移动。")
        if st.button("将当前帧标为触球", width="stretch"):
            state.contact = index
            state.contact_candidate = None
        if state.contact is None and state.contact_candidate is None:
            st.caption(f"样例预选在第 {preset[0] + 1} 帧附近，请逐帧确认。"
                       if preset else "触球帧待确认。")
        elif state.contact is not None:
            st.success(f"触球已标记：第 {state.contact + 1} 帧 · {video.times[state.contact]:.3f} s")
        st.write("在同一帧沿木色杆身中线点两下，再点「确认杆身」。可用滚轮按光标位置缩放，放大后拖动画面。")
        if state.seed_frame is None:
            st.caption("杆身待标记。")
        else:
            st.caption(f"杆身标记在第 {state.seed_frame + 1} 帧。"
                       + ("样例已填入参考线，可点击重标。" if preset else "可随时点击重标。"))
            if st.button("清除杆身标记"):
                state.seed_frame, state.seed_points = None, []
                state.contact_candidate = None
                state.revision += 1
                st.rerun()
        with st.expander("分析设置"):
            before = st.number_input("击球前时窗（秒）", .15, 4., 1.15, .05)
            after = st.number_input("击球后时窗（秒）", .10, 2., .42, .05)
            search = st.slider("横向搜索半宽（原画面像素）", 8, 70,
                               key=f"search-{state.picker_key}", value=state.search)
        options = (state.contact, state.seed_frame, tuple(map(tuple, state.seed_points)),
                   before, after, search, face_selection)
        ready = (state.contact is not None and state.seed_frame is not None
                 and state.contact_candidate is None)
        if ready and state.contact in (0, len(video.times) - 1):
            st.warning("请选择视频中间的触球帧，给击球前后各留一段画面。")
            ready = False
        if use_face and face_selection is None:
            ready = False
        if ready and face_selection and not -before <= video.times[face_selection.frame] - video.times[state.contact] < after:
            st.warning("球员标记不在分析时窗内，请在触球附近重新点选球员。")
            ready = False
        if st.button("开始分析", type="primary", disabled=not ready, width="stretch"):
            state.report = None
            try:
                with st.spinner("正在定位球杆并生成回放…"), TemporaryDirectory(prefix=".cue-result-", dir=ROOT) as temp:
                    output = Path(temp) / "cue-replay.mp4"
                    result = analyse(path, video, *options[:-1], output, face_selection=face_selection)
                    state.report = (options, *result, output.read_bytes())
            except (ValueError, OSError, cv2.error) as error:
                st.error(f"分析失败。{error}")
    if state.report and state.report[0] == options:
        results_view(state.report[1:])
    elif state.report:
        st.info("标记或设置已更新。点击「开始分析」刷新结果。")


main()
