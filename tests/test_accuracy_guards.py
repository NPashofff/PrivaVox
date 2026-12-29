"""Prompt wording, accurate-model selection and the invented-text guard."""

from __future__ import annotations

import random
import re
import time

import numpy as np
import pytest

from flow import cleanup, i18n, logfile, stt
from flow.config import FlowConfig
from flow.dictionary import EMPTY, Dictionary, _count_tokens, build_stt_prompt


# ---- STT prompt ----------------------------------------------------------------

def test_prompt_is_prose_in_the_dictation_language():
    d = Dictionary(("BgGPT", "Никола Далакчиев"))
    assert build_stt_prompt(EMPTY, language="bg") == "Това е диктовка на български език."
    assert build_stt_prompt(d, language="bg") == (
        "Това е диктовка на български език. В нея може да се споменат: BgGPT, Никола Далакчиев.")
    assert build_stt_prompt(d, language="en").startswith("This is a dictation in English. It")


def test_prompt_with_sentence_respects_the_cap():
    d = Dictionary(tuple(f"ТерминИме{i}" for i in range(200)))
    assert _count_tokens(" " + build_stt_prompt(d, 120, "bg")) <= 120


@pytest.mark.parametrize("lang", ["bg", "en"])
def test_echoed_prompt_is_never_inserted(lang):
    assert stt.is_hallucination(build_stt_prompt(EMPTY, language=lang))


# ---- accurate model --------------------------------------------------------------

@pytest.fixture
def engines(monkeypatch):
    used = []

    class Engine:
        def transcribe(self, *_a):
            return "текст"

    monkeypatch.setattr(stt, "_get_engine",
                        lambda _c, repo=None: used.append(repo) or Engine())
    return used


@pytest.mark.parametrize("downloaded, accurate, expected", [
    (True, True, FlowConfig().stt_accurate_model_repo),
    (True, False, None),
    (False, True, None),   # never downloaded silently
])
def test_accurate_model_choice(engines, monkeypatch, downloaded, accurate, expected):
    mlx = pytest.importorskip("flow.platform_darwin.stt_mlx")
    monkeypatch.setattr(mlx, "is_downloaded", lambda _r: downloaded)
    stt.transcribe(np.zeros(16_000, np.float32), "bg", FlowConfig(stt_engine="mlx"),
                   EMPTY, accurate=accurate)
    assert engines == [expected]


@pytest.mark.parametrize("config", [
    FlowConfig(stt_engine="mlx", stt_accurate_model_repo=""),
    FlowConfig(stt_engine="mlx", stt_model="small"),
    FlowConfig(stt_engine="faster-whisper-cpu"),
])
def test_accurate_model_off(config):
    assert stt.resolve_accurate_model(config) is None


# ---- invented text ---------------------------------------------------------------

@pytest.mark.parametrize("raw, invented", [
    ("И маликак да купите мезь, я вам ездастанет по бърсу",
     "Има ли възможност да купите месо, защото ви трябва бързо?"),
    ("Причината", "Причината е, че не мога да обработвам изображения."),
    ("И маликак да купите мезь, я вам ездастанет по бърсу", "Имате ли нужда от нещо друго?"),
])
def test_invented_text_falls_back_to_the_transcript(monkeypatch, raw, invented):
    monkeypatch.setattr(cleanup, "_call_ollama", lambda *_a: (invented, None, 0.1))
    r = cleanup.clean_transcript(raw, FlowConfig(), EMPTY)
    assert r.used_fallback and r.text == raw


@pytest.mark.parametrize("raw, cleaned", [
    ("Съемо за проба.", "Съберете се за проба."),
    ("Революдя си компилира", "Революцията си компилира."),
    ("Запази този файл на desktop", "Запази този файл на работния плот."),
    ("отвори гитхъб екшънс", "Отвори GitHub Actions."),
    ("гитхъб екшънс дашборд", "GitHub Actions dashboard"),
    ("ъъъ обади се ами на георги утре не чакай всъщност в петък след обяд",
     "Обади се на Георги в петък след обяд."),
    ("um can you send me the the budget file by monday no wait actually by friday",
     "Can you send me the budget file by Friday?"),
])
def test_honest_cleanup_passes(raw, cleaned):
    assert cleanup.looks_like_refusal_or_meta(cleaned, raw) is None


@pytest.mark.parametrize("raw, cleaned", [
    ("не мога да дойда ами утре", "Не мога да дойда утре."),
    ("ами ето ти снимките от вчера", "Ето ти снимките от вчера."),
    ("разбира се ще го направя", "Разбира се, ще го направя."),
    ("um sure let's meet at noon", "Sure, let's meet at noon."),
    ("i cant open the file", "I can't open the file."),
    ("i cant come um today", "I cannot come today."),
    ("немога да дойда утре ъъ на срещата", "Не мога да дойда утре на срещата."),
])
def test_what_the_speaker_said_is_no_refusal(raw, cleaned):
    assert cleanup.looks_like_refusal_or_meta(cleaned, raw) is None


@pytest.mark.parametrize("raw, answer", [
    ("което е важно за срещата утре", "Ето какво е важно за срещата утре."),
    ("не мога да отворя файла", "Съжалявам, не мога да отворя файла."),
    ("прати ми снимките", "Разбира се, прати ми снимките."),
])
def test_refusals_nobody_said_are_still_rejected(raw, answer):
    assert "отговори" in cleanup.looks_like_refusal_or_meta(answer, raw)


@pytest.mark.parametrize("answer", ["", "Sure, here it is.", "а\nб\nв\nг", "дума " * 60])
def test_rejection_reasons_are_translated(monkeypatch, answer):
    monkeypatch.setattr(i18n, "_LANG", "bg")
    in_bulgarian = cleanup.looks_like_refusal_or_meta(answer.strip(), "прати го")
    monkeypatch.setattr(i18n, "_LANG", "en")
    in_english = cleanup.looks_like_refusal_or_meta(answer.strip(), "прати го")
    assert re.search("[а-я]", in_bulgarian) and not re.search("[а-я]", in_english)
    assert len(in_bulgarian) <= 60  # all the Windows pill has room for


def test_rejected_text_stays_out_of_the_log(monkeypatch, capsys):
    monkeypatch.setattr(logfile, "_with_text", False)
    assert cleanup.looks_like_refusal_or_meta("Имате ли нужда от нещо друго?", "мезь по бърсу")
    assert cleanup.looks_like_refusal_or_meta("Купи хляб.", "купи хляб и сирене")
    printed = capsys.readouterr().out
    assert "отхвърлен" in printed and "изпуснати" in printed
    assert "нужда" not in printed and "сирене" not in printed


# ---- dropped text ----------------------------------------------------------------

@pytest.mark.parametrize("raw, cleaned", [
    # a whole sentence
    ("Прати офертата на клиента. Ако се забавиш, обади се на Петя.", "Прати офертата на клиента."),
    ("Качи снимките. Не ги изтривай от телефона.", "Качи снимките."),
    ("Send the invoice. Then call the client about the refund.", "Send the invoice."),
    # a needed word
    ("купи хляб и сирене", "Купи хляб."),
    ("Прати го до Иван и до Мария в понеделник", "Прати го до Иван в понеделник."),
    ("Не го изпращай днес.", "Изпрати го днес."),
    ("do not send it", "Send it."),
    ("Не ми го пращай, моля.", "Пращай, моля."),
    # a clause of two words
    ("Полей цветята, нахрани котката и пусни пералнята.", "Полей цветята и пусни пералнята."),
    ("Open the file, change the title and save it as a copy.",
     "Open the file and save it as a copy."),
    # a sentence of small words and words that are said elsewhere too
    ("Напомни ми за одобрението. Мисля, че не трябва одобрението да се чака. Какво одобрение е?",
     "Напомни ми за одобрението. Какво одобрение е?"),
    # a negation, also with another one near
    ("Не казвай на Иван и не плащай.", "Не казвай на Иван и плащай."),
    ("Няма проблем с поръчката.", "Има проблем с поръчката."),
    ("Не съм съгласен с цената. Не мога да чакам повече.",
     "Съгласен съм с цената. Не мога да чакам повече."),
    ("Недей да пускаш новата версия преди тестовете.", "Пускай новата версия преди тестовете."),
    ("There is no budget for this project.", "There is budget for this project."),
    ("The payment wasn't approved by the bank.", "The payment was approved by the bank."),
    ("Send the coffee without sugar.", "Send the coffee with sugar."),
    # words that also announce a correction
    ("Прати файла. Не ме чакай за срещата.", "Прати файла."),
    ("Call the client. Don't wait for the invoice.", "Call the client."),
    # the correction went, the rejected value stayed
    ("Срещата е в сряда, не, четвъртък.", "Срещата е в сряда."),
    ("ами сложи два лимона не три лимона в списъка", "Сложи два лимона в списъка."),
    ("Премести файла в папката с документи, поправка, в папката със снимки.",
     "Премести файла в папката с документи."),
    ("Meet me on Monday, sorry, I meant to say on Tuesday.", "Meet me on Monday."),
    # also with a comma only before the marker (recorded BgGPT answers)
    ("Проектът започва през март, тоест през април, и ще продължи до края на септември.",
     "Проектът започва през март и ще продължи до края на септември."),
    ("Абонаментът изтича след десет дни, тоест след десет седмици.",
     "Абонаментът изтича след десет дни."),
    ("The password expires in ten days, I mean ten weeks, so change it before March.",
     "The password expires in ten days, so change it before March."),
    ("Проблемът е в login page-а, I mean в signup page-а, не в базата.",
     "Проблемът е в login page-а."),
    # an apology after a whole clause takes nothing back (recorded too)
    ("Забравих ключовете, извинявай, можеш ли да ми отвориш?", "Можеш ли да ми отвориш?"),
    ("I broke the lamp, sorry, I'll buy you a new one.", "I'll buy you a new one."),
    # an answering "не," does not stand for the one that negates
    ("Не, не искам да участвам.", "Не, искам да участвам."),
    ("Не, не го купувай.", "Не, купувай го."),
    ("No, I don't want it.", "No, I want it."),
    ("She isn't here.", "She is here."),
    ("Не сме.", "Сме."),
    # the correction turned the sentence around, the answer did not (recorded)
    ("Няма да ходим на село, или не, ще ходим, но в неделя.", "Няма да ходим на село в неделя."),
    ("Мини през офиса, не, не минавай през офиса, затворен е.", "Минавай през офиса."),
    ("We are not closing on Friday, no, we are closing on Friday, but only at noon.",
     "We are not closing on Friday, but only at noon."),
    ("Не пращай имейла днес, всъщност го прати утре сутринта.",
     "Не пращай имейла утре сутринта."),
    # each negation of its own, no correction
    ("Не купувай ябълки, не купувай круши.", "Купувай круши."),
    ("Не казвай на Вера, не, на Мария.", "Кажи на Мария."),
    # the correction is fine, but what came after it is gone
    ("Напомни ми за срещата в три, не, в четири, и поръчай цветя за Деси.",
     "Напомни ми за срещата в четири."),
    # more than what "не, чакай" took back
    ("Прегледай целия договор и провери датите. Подготви списък с въпроси. Не, чакай, прати го утре.",
     "Прати го утре."),
])
def test_dropped_text_falls_back_to_the_transcript(monkeypatch, raw, cleaned):
    monkeypatch.setattr(cleanup, "_call_ollama", lambda *_a: (cleaned, None, 0.1))
    r = cleanup.clean_transcript(raw, FlowConfig(), EMPTY)
    assert r.used_fallback and r.text == raw


@pytest.mark.parametrize("raw, cleaned", [
    # self-corrections
    ("Срещата е в понеделник. Не, чакай, във вторник.", "Срещата е във вторник."),
    ("срещата е в шест в офиса не чакай в седем в офиса", "Срещата е в седем в офиса."),
    ("Срещата е в сряда, не, четвъртък.", "Срещата е в четвъртък."),
    ("купи шест не осем билета", "Купи осем билета."),
    ("срещата е на пети не на шести май", "Срещата е на шести май."),
    ("срещата е в шест не чакай в шест и половина", "Срещата е в шест и половина."),
    ("send it on tuesday wait wednesday", "Send it on Wednesday."),
    ("Прати го на Иван, ъъ, извинявай, на Мария.", "Прати го на Мария."),
    ("the budget is five hundred, no, six hundred dollars", "The budget is 600 dollars."),
    # fillers, repetitions, false starts
    ("ъъъ говорих с колегите и те, нали, казаха, че един вид ще се забави",
     "Говорих с колегите и те казаха, че ще се забави."),
    ("трябва да опра оправим сървъра сървъра", "Трябва да оправим сървъра."),
    ("the steps are, you know, totally outdated", "The steps are outdated."),
    ("um I was thinking maybe we should, you know, meet later", "Maybe we should meet later."),
    # respelled
    ("отволи влатата и ми подай молива", "Отвори вратата и ми подай молива."),
    ("струва двайсет и пет лева", "Струва 25 лева."),
    ("let's meet at five thirty pm", "Let's meet at 5:30 PM."),
    ("отвори гит хъб и докер компоуз файла", "Отвори GitHub и docker-compose файла."),
    ("прати го през ви пи ен", "Прати го през VPN."),
    ("компилирай го на ново от тук", "Компилирай го наново оттук."),
    ("I do not know him", "I don't know him."),
    ("Meet me at half past five.", "Meet me at 5:30."),
    ("on the twenty first of may", "On the 21st of May."),
    ("Срещата е на тринайсети март в осем и половина", "Срещата е на 13 март в 8:30."),
    ("струва петдесет евро", "Струва 50 €."),
    # a negation in other words, or none
    ("не ъъ не искам да ходя", "Не искам да ходя."),
    ("Не, не искам захар.", "Не искам захар."),
    ("не ще дойда утре", "Не, ще дойда утре."),
    # a negation that was taken back
    ("Не каня Росен, не, чакай, каня го, той се извини.", "Каня го, той се извини."),
    ("Don't buy the tickets, no wait, buy them now.", "Buy them now."),
    ("Don't call the bank, actually call them today.", "Call the bank today."),
    ("Не затваряй прозореца, чакай, затвори го.", "Затвори го."),
    ("Не съм гладна, всъщност съм гладна.", "Гладна съм."),
    ("Don't invite Paul, sorry, invite Paul.", "Invite Paul."),
    ("Don't print the slides, wait, print them, but only in black.", "Print the slides in black."),
    ("Няма да ходим на село, или не, ще ходим, но в неделя.", "Ще ходим на село в неделя."),
    ("Мини през офиса, не, не минавай през офиса, затворен е.",
     "Не минавай през офиса, затворен е."),
    ("Изпрати поканите на колегите от Варна, не, не на тях, на колегите от Русе.",
     "Изпрати поканите на колегите от Русе."),
    # an opening that says nothing yet (recorded)
    ("Sorry I meant to say that the party is on Saturday.", "The party is on Saturday."),
    ("I just wanted to say that the soup was great.", "The soup was great."),
    # a contrast may go
    ("Майсторът идва в седем, а не в шест.", "Майсторът идва в седем."),
    ("Автобусът тръгва в пет и десет, а не в пет.", "Автобусът тръгва в пет и десет."),
    ("The dinner starts at eight, not at seven.", "The dinner starts at eight."),
    ("um sorry I meant to say that the plumber is coming at five not at four",
     "The plumber is coming at five."),
    ("Wait for me at the entrance, not at the gate.", "Wait for me at the entrance."),
    ("no i think it is fine", "I think it is fine."),
    ("Виж дали няма малка версия", "Виж дали има малка версия."),
    # a single word: not worth bringing the whole transcript back
    ("купи две кутии боя", "Купи кутии боя."),
])
def test_what_cleanup_may_drop(raw, cleaned):
    assert cleanup.dropped_words(cleaned, raw) == []


# Invented dictations with what BgGPT 4B really made of them.
@pytest.mark.parametrize("raw, cleaned", [
    # the value the speaker took back must not return with the transcript
    ("Прати имейл на целия екип по продажбите, не, само на Петър.", "Прати имейл на Петър."),
    ("Боядисай кухнята в бяло, или не, по-добре в жълто.", "Боядисай кухнята в жълто."),
    ("Кажи на Елена да донесе лаптопа, не лаптопа, таблета.",
     "Кажи на Елена да донесе таблета."),
    ("Отвори проекта за клиента от Бургас, чакай, не този, а проекта за клиента от Русе.",
     "Отвори проекта за клиента от Русе."),
    ("Обади се на майстора за покрива в понеделник сутринта, не, обади се във вторник вечерта.",
     "Обади се на майстора за покрива във вторник вечерта."),
    ("Купи подарък на Деси, книга, не, по-скоро шал или ръкавици.",
     "Купи шал или ръкавици за Деси."),
    ("Качи видеото в общата папка, не там, а в папката на проекта.",
     "Качи видеото в папката на проекта."),
    ("Трябва да платим наема до пети, грешка, до десети всеки месец.",
     "Трябва да платим наема до десети всеки месец."),
    ("Обади се на хотела и попитай за паркинг, не, забрави, попитай за закуска.",
     "Обади се на хотела и попитай за закуска."),
    ("Билетите са по двайсет лева, не, лъжа, по двайсет и пет лева.",
     "Билетите са по двайсет и пет лева."),
    ("The deadline is March third, correction, March fifth.", "The deadline is March fifth."),
    ("Schedule the demo for next Monday morning, sorry, next Thursday morning.",
     "Schedule the demo for next Thursday morning."),
    ("Set the alarm for six thirty, make that seven o'clock.",
     "Set the alarm for seven o'clock."),
    ("Add milk and eggs to the list, oh wait, not eggs, butter.",
     "Add milk and butter to the list."),
    ("Put the meeting in the small room, not the small room, the big one upstairs.",
     "Put the meeting in the big room upstairs."),
    ("um the train leaves at seven no wait at eight from platform four",
     "The train leaves at eight from platform four."),
    # numbers
    ("купих кола бе моделът е от две хиляди и осемнайсета година",
     "Купих кола, моделът е от 2018 година."),
    ("роден съм на трийсети май хиляда деветстотин осемдесет и пета година",
     "Роден съм на 30 май 1985 година."),
    ("the store opens at half past nine on sundays",
     "The store opens at nine thirty on Sundays."),
    # spoken punctuation
    ("my email is john dot smith at gmail dot com", "my email is john.smith@gmail.com"),
    ("write to anna comma the meeting is moved period new paragraph thanks",
     "Write to Anna: The meeting is moved. Thanks."),
    ("добро утро удивителен знак нов ред кога ще пристигнете въпросителен знак",
     "Добро утро. Кога ще пристигнете?"),
    # empty phrases
    ("така да се каже ние нямаме избор", "Ние нямаме избор."),
    ("в общи линии проектът върви добре но закъсняваме с една седмица",
     "Проектът върви добре, но закъсняваме с една седмица."),
    ("um so basically what i wanted to say is that the project is late and we need more people",
     "The project is late and we need more people."),
    ("I don't know um let's ask the neighbours maybe", "Let's ask the neighbours maybe."),
])
def test_recorded_good_cleanups_pass(raw, cleaned):
    assert cleanup.looks_like_refusal_or_meta(cleaned, raw) is None


def test_long_dictations_are_checked_quickly():
    letters = random.Random(1)
    words = ["".join(letters.choices("абвгдежзиклмнопрст", k=7)) for _ in range(450)]
    start = time.monotonic()
    assert len(cleanup.dropped_words(" ".join(words[:225]), " ".join(words))) > 100
    assert time.monotonic() - start < 2.0
