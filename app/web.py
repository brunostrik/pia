"""Interface web local (opcional) — Gradio, servida em 127.0.0.1.

100% offline: o servidor escuta apenas em localhost e nenhum componente usa
CDN/recursos remotos (css/js sao embutidos). Se `share=True` fosse usado ele
criaria um tunel — por isso esta explicitamente desligado.

Uso:  python app/web.py    -> abra http://127.0.0.1:7860 no navegador
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

CSS = """
.chat-title {text-align:center}
footer {visibility:hidden}
"""


def build_ui():
    import gradio as gr  # type: ignore
    from chat import Assistant

    bot = Assistant()

    def respond(message: str, history: list[dict]) -> str:
        if not message.strip():
            return "(pergunta vazia)"
        answer, sources = bot.ask(message, history=history)
        if sources:
            answer += "\n\n---\n*Fontes locais: " + ", ".join(sources) + "*"
        return answer

    theme = gr.themes.Soft(primary_hue="green")
    with gr.Blocks(title="Lusitana - Ciencias", css=CSS, theme=theme) as ui:
        gr.Markdown("# 🌿 Lusitana\nAssistente de ciências em português — roda 100% nesta máquina.")
        chatbot = gr.Chatbot(height=520, label="Conversa")
        box = gr.Textbox(placeholder="Ex.: O que é a fotossíntese?",
                         label="Sua pergunta", lines=2)
        clear = gr.ClearButton([box], value="Limpar")

        def send(msg, hist):
            return "", hist + [{"role": "user", "content": msg}]

        def reply(hist):
            msg = hist[-1]["content"] if hist else ""
            ans = respond(msg, hist[:-1])
            return hist + [{"role": "assistant", "content": ans}]

        box.submit(send, [box, chatbot], [box, chatbot]).then(reply, chatbot, chatbot)
        clear.click(lambda: None, None, chatbot)

    return ui


if __name__ == "__main__":
    ui = build_ui()
    # server_name 127.0.0.1 + share=False => nada sai da maquina
    ui.launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=True)
