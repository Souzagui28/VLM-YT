import gradio as gr
import pandas as pd
import os

# ==========================================
# 1. Configurações Iniciais
# ==========================================
# Substitua pelo caminho do seu CSV real
ARQUIVO_ENTRADA = 'data/LeBron_James_block_Game_7_Finals_2016/LeBron_James_block_Game_7_Finals_2016.csv'
ARQUIVO_SAIDA = 'data/LeBron_James_block_Game_7_Finals_2016/LeBron_James_block_Game_7_Finals_2016_annotated.csv'

# # Criando dados fictícios apenas para você testar o script agora mesmo
# if not os.path.exists(ARQUIVO_ENTRADA):
#     pd.DataFrame({
#         'video_id': ['jNQXAC9IVRw', 'dQw4w9WgXcQ', 'Z1BCujX3pw8'], # IDs reais do YouTube
#         'texto_longo': [
#             'Primeiro vídeo do YouTube (Me at the zoo). Descrição bem longa com vários detalhes que antes ficavam cortados na planilha do Excel...', 
#             'Never Gonna Give You Up. Aqui vai mais texto de metadados para você ler confortavelmente.', 
#             'Vídeo explicativo aleatório. Metadados textuais sobre o conteúdo do vídeo.'
#         ]
#     }).to_csv(ARQUIVO_ENTRADA, index=False)

# ==========================================
# 2. Lógica do Aplicativo
# ==========================================
def criar_iframe_youtube(video_id):
    """Cria o HTML para embutir o vídeo do YouTube usando o ID"""
    return f'''
    <iframe width="100%" height="315" 
    src="https://www.youtube.com/embed/{video_id}" 
    frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
    allowfullscreen></iframe>
    '''

def carregar_instancia(idx, df):
    """Carrega os dados da linha atual para a tela"""
    if idx >= len(df):
        return "<h2>🎉 Fim dos dados! Tudo anotado.</h2>", "Não há mais textos.", f"Progresso: {len(df)}/{len(df)}"
    
    linha = df.iloc[idx]
    video_id = linha['video_id']
    texto = linha['video_description']
    
    html_player = criar_iframe_youtube(video_id)
    progresso = f"Progresso: {idx + 1} de {len(df)}"
    
    return html_player, texto, progresso

def salvar_e_avancar(classe_escolhida, idx, df):
    """Salva a anotação e avança para o próximo"""
    if idx >= len(df):
        return idx, *carregar_instancia(idx, df)
    
    # Pega a linha atual e adiciona o ground-truth
    linha_atual = df.iloc[idx].copy()
    linha_atual['ground_truth'] = classe_escolhida
    
    # Salva no CSV de saída (adiciona a linha no final do arquivo)
    df_salvar = pd.DataFrame([linha_atual])
    df_salvar.to_csv(ARQUIVO_SAIDA, mode='a', header=not os.path.exists(ARQUIVO_SAIDA), index=False)
    
    # Avança o índice
    novo_idx = idx + 1
    html_player, texto, progresso = carregar_instancia(novo_idx, df)
    
    return novo_idx, html_player, texto, progresso

# ==========================================
# 3. Interface Gradio
# ==========================================
# Carregamos o dataframe para a memória
df_dados = pd.read_csv(ARQUIVO_ENTRADA)

with gr.Blocks(theme=gr.themes.Soft()) as interface:
    gr.Markdown("# 🏷️ Anotador Rápido de Vídeos")
    
    # Estados invisíveis para controlar onde estamos
    estado_idx = gr.State(0)
    estado_df = gr.State(df_dados)
    
    with gr.Row():
        # Coluna da Esquerda (Vídeo e Progresso)
        with gr.Column(scale=1):
            texto_progresso = gr.Markdown()
            player_video = gr.HTML()
            
        # Coluna da Direita (Texto e Botões)
        with gr.Column(scale=1):
            caixa_texto = gr.Textbox(label="Metadados do Vídeo", lines=12, interactive=False)
            
            gr.Markdown("### Anotar Ground-Truth:")
            with gr.Row():
                # Edite os nomes dos botões para as suas classes reais
                btn_classe_1 = gr.Button("🟢 Classe Positiva", variant="primary")
                btn_classe_2 = gr.Button("🔴 Classe Negativa", variant="stop")
                # Você pode adicionar mais botões aqui se tiver mais classes
                btn_pular = gr.Button("⏭️ Pular / Duvidoso")

    # Inicializa a primeira tela quando abre
    interface.load(
        fn=carregar_instancia, 
        inputs=[estado_idx, estado_df], 
        outputs=[player_video, caixa_texto, texto_progresso]
    )
    
    # Ações dos botões
    btn_classe_1.click(
        fn=lambda idx, df: salvar_e_avancar(1, idx, df),
        inputs=[estado_idx, estado_df],
        outputs=[estado_idx, player_video, caixa_texto, texto_progresso]
    )
    
    btn_classe_2.click(
        fn=lambda idx, df: salvar_e_avancar(0, idx, df),
        inputs=[estado_idx, estado_df],
        outputs=[estado_idx, player_video, caixa_texto, texto_progresso]
    )
    
    btn_pular.click(
        fn=lambda idx, df: salvar_e_avancar("Pular", idx, df),
        inputs=[estado_idx, estado_df],
        outputs=[estado_idx, player_video, caixa_texto, texto_progresso]
    )

# Roda o servidor local
if __name__ == "__main__":
    interface.launch(inbrowser=True)