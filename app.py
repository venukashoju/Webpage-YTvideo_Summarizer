import validators
import traceback
import streamlit as st
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader,UnstructuredURLLoader


st.set_page_config(page_title="Langchain: Summarize Text From YT or Website",page_icon="🦜",layout="wide")
st.title("🦜 Langchain: Summarize Text From YT or Website")
st.subheader('Summarize URL')


with st.sidebar:
    groq_api_key=st.text_input("Groq API Key",value="",type="password")
generic_url=st.text_input("URL",label_visibility="collapsed")
llm=ChatGroq(groq_api_key=groq_api_key,model_name="openai/gpt-oss-20b")

prompt_template="""
Provide a summary of the following content in 300 words:
Content:{text}

"""

prompt=PromptTemplate(
    template=prompt_template,
    input_variables=["text"]
)

if st.button("Summarize the content from YT or Website"):
    if not groq_api_key.strip() or not generic_url.strip():
        st.error("Please provide the information")
    elif not validators.url(generic_url):
        st.error("Please enter a valid url. It can may b YT video url or website url")
    else:
        try:
            with st.spinner("Waiting..."):
                if "youtube.com" in generic_url:
                    loader=YoutubeLoader.from_youtube_url(generic_url,add_video_info=True, language=["en"],translation="en")
                else:
                    loader=UnstructuredURLLoader(urls=[generic_url],ssl_verify=False,headers={"User-Agent":"Mozilla/5.0 (Macintosh; Intel Mac OS X13_5_1) AppleWebkit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"})
                docs=loader.load()
                st.write(docs)

                chain=load_summarize_chain(llm=llm,chain_type='stuff',prompt=prompt)
                output_summmary=chain.run(docs)

                st.success(output_summmary)
        except Exception as e:
            st.exception(f"Exception:{e}")
            st.write(traceback.print_exc())

