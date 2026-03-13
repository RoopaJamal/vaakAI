import axios from "axios";

const BASE_URL = "http://localhost:5000";

export const translateText = async (text, srcLang, tgtLang) => {
  const response = await axios.post(`${BASE_URL}/translate`, {
    text: text,
    src_lang: srcLang,
    tgt_lang: tgtLang,
  });
  return response.data;
};

export const fetchLanguages = async () => {
  const response = await axios.get(`${BASE_URL}/languages`);
  return response.data.languages;
};