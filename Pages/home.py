import streamlit as st

# --- TÍTULO EN GRANDE Y SUBTÍTULO ---
st.markdown(
    """
    <h1 style='font-size: 3rem; margin-bottom: 0.2rem;'>
        Proyecto VIII
    </h1>
    <h2 style='font-size: 3rem; margin-bottom: 0.1rem;'>
            Violencia sexual
    </h2>
    <p style='font-size: 1.2rem; color: #666; margin-bottom: 1.5rem;'>
        Estudio sobre la violencia física
    </p>
    """,
    unsafe_allow_html=True,
)

# --- APARTADO DE EDITORES DEL ESTUDIO ---
with st.container(border=True):
    st.markdown("#### Editores del estudio")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Leidy Carolina Meneses**")
        st.caption("Data Analyts")

    with col2:
        st.markdown("**Miguel López**")
        st.caption("Data Analyts")

st.divider()