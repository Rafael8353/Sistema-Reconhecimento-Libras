"""
audio_async.py

Fala assincrona (Text-to-Speech) usando pyttsx3, extraida do main.py para
ser reutilizada tanto pela versao simples (janela OpenCV) quanto pela
interface grafica (gui_app.py).

Historico do bug "fala a primeira letra e depois emudece" (Windows):
  1a tentativa: manter UMA thread de audio viva o tempo todo, com UM
    engine criado dentro dela (resolveu o problema de thread errada criar
    o engine, mas o emudecimento depois da 1a fala continuou).
  2a tentativa: manter a mesma thread, mas criar um engine NOVO
    (pyttsx3.init()) a cada fala. Nao resolveu completamente: na pratica,
    o pyttsx3 guarda os engines num cache interno (por nome de driver), e
    mesmo "descartando" a variavel Python, o objeto COM antigo as vezes
    nao e liberado a tempo pelo coletor de lixo, entao o pyttsx3.init()
    seguinte podia devolver o MESMO engine (ja "preso") por baixo dos
    panos.
  3a tentativa (atual): alem de um engine novo, cada fala roda numa
    THREAD do sistema operacional totalmente nova e descartavel - a
    thread e criada, fala UMA frase, e termina. Isso forca o Windows a
    encerrar de verdade o apartamento COM daquela fala quando a thread
    morre, em vez de depender do coletor de lixo do Python. A fila
    (queue.Queue) + uma thread "despachante" fixa continuam garantindo
    que as falas saem na ordem certa e nunca duas ao mesmo tempo (o
    despachante so pega a proxima fala da fila depois que a thread da
    fala anterior realmente terminou - thread.join()).

Outros sistemas
---------------
O pyttsx3 e usado so no Windows. No Mac, o driver dele depende do PyObjC e
costuma travar fora da thread principal; por isso usamos o comando "say",
que ja vem no macOS (com a voz em portugues "Luciana", se instalada). No
Linux usamos o espeak-ng (ou espeak), instalado pelo gerenciador de pacotes
da distribuicao. Sem nenhum mecanismo disponivel, o programa continua
funcionando, so que sem voz (avisa uma vez no terminal).
"""

import queue
import shutil
import subprocess
import sys
import threading


def _falar_windows(texto):
    import pyttsx3  # importado aqui: o pacote so e instalado no Windows
    engine = pyttsx3.init()
    engine.say(texto)
    engine.runAndWait()
    engine.stop()


def _falar_mac(texto):
    # tenta a voz em portugues; se ela nao estiver instalada, usa a padrao
    resultado = subprocess.run(["say", "-v", "Luciana", texto], capture_output=True)
    if resultado.returncode != 0:
        subprocess.run(["say", texto], capture_output=True)


def _falar_linux(texto):
    programa = shutil.which("espeak-ng") or shutil.which("espeak")
    if programa is None:
        raise RuntimeError("instale o espeak-ng para ter voz (ex.: sudo apt install espeak-ng)")
    subprocess.run([programa, "-v", "pt-br", texto], capture_output=True)


if sys.platform.startswith("win"):
    _falar_no_sistema = _falar_windows
elif sys.platform == "darwin":
    _falar_no_sistema = _falar_mac
else:
    _falar_no_sistema = _falar_linux


class FalanteAssincrono:
    def __init__(self):
        self._fila = queue.Queue()
        self._thread_despachante = threading.Thread(target=self._despachante, daemon=True)
        self._thread_despachante.start()

    def _despachante(self):
        """Roda pra sempre numa unica thread fixa, so para tirar textos da
        fila IN ORDEM e, para cada um, criar e aguardar uma thread nova e
        descartavel que efetivamente fala (ver explicacao no topo do
        arquivo)."""
        while True:
            texto = self._fila.get()
            if texto is None:  # sinal de encerramento
                break
            if not texto:
                continue

            thread_desta_fala = threading.Thread(target=self._falar_uma_vez, args=(texto,))
            thread_desta_fala.start()
            thread_desta_fala.join()  # espera esta fala terminar antes de pegar a proxima

    def _falar_uma_vez(self, texto):
        try:
            _falar_no_sistema(texto)
        except Exception as e:
            if not getattr(self, "_ja_avisou", False):
                print(f"Aviso: a voz nao esta disponivel ({e}). O programa segue sem audio.")
                self._ja_avisou = True

    def falar(self, texto):
        self._fila.put(texto)

    def parar(self):
        self._fila.put(None)
