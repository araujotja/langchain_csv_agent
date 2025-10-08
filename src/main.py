import streamlit as st

# Importa o agente de análise de dados
from agents.data_analyst import DataAnalysisAgent, load_data

# --- Configuração da Página ---
st.set_page_config(page_title="EDA Agent", layout="wide", page_icon="🤖")

# --- Título e Descrição ---
st.title("🤖 Análise de Dados Interativa")
st.markdown("""
#### Bem-vindo à sua interface de análise de dados.

**Como usar?**
1.  **Faça o upload do seu arquivo**: Use o menu na barra lateral para carregar um arquivo `.csv` ou um `.zip` contendo um CSV.
2.  **Converse com o agente**: Após o upload, envie mensagens para solicitar análises ou gráficos.
3.  **Visualize os resultados**: O agente responderá com texto ou gráficos interativos do Plotly.

> **Exemplo de prompt**: "Faça uma análise descritiva dos dados"
""")


# --- Funções Auxiliares ---
@st.cache_resource
def get_agent():
    """Cria e cacheia a instância do agente para evitar recriação."""
    return DataAnalysisAgent()


def setup_sidebar():
    """Configura a barra lateral para upload de arquivo e retorna o status."""
    st.header("📤 Upload de Arquivo")

    uploaded_file = st.file_uploader(
        "Escolha um arquivo .csv ou .zip", type=["csv", "zip"]
    )

    csv_separator = st.radio(
        "Selecione o separador (para arquivos CSV)",
        (",", ";", "outro"),
        key="separator",
    )

    if csv_separator == "outro":
        csv_separator = st.text_input("Insira o separador do arquivo")

    if uploaded_file:
        if "welcome" in st.session_state.messages[0]:
            st.session_state.messages.pop(0)

        try:
            # Carrega os dados diretamente, sem passar pelo agente
            with st.spinner("Analisando o arquivo..."):
                # Passa o separador como um argumento nomeado
                response, table = load_data(uploaded_file, separator=csv_separator)
                st.session_state.messages.append(
                    {"role": "assistant", "content": response, "table": table}
                )

        except Exception as e:
            st.error(f"Erro ao carregar o arquivo: {e}")


@st.fragment
def chat_interface(agent):
    """Exibe o histórico de mensagens e gráficos da sessão."""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            # Verifica se a 'mensagem' é um objeto de gráfico Plotly
            if "content" in message:
                st.write(message["content"])
            if "table" in message and message["table"] is not None:
                st.dataframe(message["table"])
            if "chart" in message and message["chart"] is not None:
                st.plotly_chart(message["chart"], use_container_width=True)

    if prompt := st.chat_input("Converse com o agente...", width=500):
        # Adiciona a mensagem do usuário ao histórico e a exibe
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Gera e exibe a resposta do agente
        with st.chat_message("assistant"):
            with st.spinner("Pensando..."):
                # A ferramenta do agente pode adicionar gráficos ao histórico
                response_content = agent.run(prompt)

                # Verifica se um gráfico foi adicionado pela ferramenta do agente
                # e o exibe imediatamente.
                last_message = st.session_state.messages[-1]
                if "chart" in last_message and last_message["chart"] is not None:
                    st.plotly_chart(last_message["chart"], use_container_width=True)

                # Adiciona a resposta de texto ao histórico
                st.session_state.messages.append(
                    {"role": "assistant", "content": response_content}
                )
                st.rerun(scope="fragment")


def main():
    """Função principal que executa a aplicação Streamlit."""
    # --- Gerenciamento de Estado ---
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Olá! Por favor, carregue um arquivo CSV ou ZIP para começar.",
                "welcome": True,
            }
        ]

    agent = get_agent()
    with st.sidebar:
        setup_sidebar()
    st.divider()
    chat_interface(agent)


if __name__ == "__main__":
    main()
