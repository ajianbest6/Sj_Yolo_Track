# 基于 gradio 库的网页界面设计(待完善)

import gradio as gr

def play_video(video):
    return video  # 返回视频用于播放预览

with gr.Blocks(title="目标检测系统") as demo:
    gr.Markdown("# 目标检测系统")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 上传视频")
            video_input = gr.Video(label="上传视频文件", interactive=True)

        with gr.Column():
            gr.Markdown("### 视频预览")
            video_output = gr.Video(label="处理结果预览", interactive=False)

    with gr.Row():
        with gr.Column():
            play_btn = gr.Button("▶ 播放视频")
    
    play_btn.click(
        fn=play_video,
        inputs=video_input,
        outputs=video_output
    )

demo.launch(share=True)