"""flow.mixed_language: translated English words come back, nothing else moves."""
import pytest

from flow import cleanup
from flow.config import FlowConfig
from flow.dictionary import EMPTY
from flow.mixed_language import keep_english


@pytest.mark.parametrize("raw, cleaned, expected", [
    # real BgGPT answers
    ("Трябва да оправим този bug преди следващия release.",
     "Трябва да оправим този бъг преди следващия релийз.",
     "Трябва да оправим този bug преди следващия release."),
    ("Имаме meeting с клиента в четвъртък, подготви presentation и budget.",
     "Имаме среща с клиента в четвъртък, подготви презентация и бюджет.",
     "Имаме meeting с клиента в четвъртък, подготви presentation и budget."),
    ("Смени password-а и активирай two factor authentication.",
     "Смени паролата и активирай двуфакторна автентикация.",
     "Смени password-а и активирай two factor authentication."),
    ("ъъ нали ще дойдеш ами на meeting-а утре", "Нали ще дойдеш на срещата утре?",
     "Нали ще дойдеш на meeting-а утре?"),
    ("Запази този файл на desktop", "Запази този файл на работния плот.",
     "Запази този файл на desktop."),
    ("да не излиза долу в nav-бара, а горе", "Да не излиза долу в навигационния бар, а горе.",
     "Да не излиза долу в nav-бара, а горе."),
    # corrections of the words around stay
    ("отволи settings и пловери сълвъра", "Отвори настройките и провери сървъра.",
     "Отвори settings и провери сървъра."),
    # sentence start, punctuation and line breaks
    ("meeting-ът е утре", "Срещата е утре.", "Meeting-ът е утре."),
    ("провери (backup) файла", "Провери (резервния) файл.", "Провери (backup) файл."),
    ("първо backup после update", "Първо архив.\nПосле обновяване.",
     "Първо backup.\nПосле update."),
    # commas between neighbouring words, as cleaned or, when merged, as heard
    ("Имаме task, bug, feature за release", "Имаме задача, бъг, функция за релийз.",
     "Имаме task, bug, feature за release."),
    ("имаме task bug feature за release", "Имаме задача, бъг, функция за релийз.",
     "Имаме task, bug, feature за release."),
    ("прати task, bug report на Петър", "Прати задача, доклад за грешка на Петър.",
     "Прати task, bug report на Петър."),
    # a number written out is not part of the English word after it
    ("Имаме 3 meeting-а днес", "Имаме три срещи днес.", "Имаме три meeting-а днес."),
    ("Имаме 25 meeting-а днес", "Имаме двайсет и пет срещи днес.",
     "Имаме двайсет и пет meeting-а днес."),
    ("имаме 1 meeting и 5 task-а", "Имаме една среща и пет задачи.",
     "Имаме една meeting и пет task-а."),
    # what the speaker took back in English stays out, and so do the fillers
    ("Срещата е в Monday no wait Tuesday", "Срещата е във вторник.", "Срещата е в Tuesday."),
    ("Качи го на staging, actually, production", "Качи го на продукция.",
     "Качи го на production."),
    ("Срещата с клиента е в Monday, no, Tuesday следобед", "Срещата с клиента е в сряда следобед.",
     "Срещата с клиента е в Tuesday следобед."),
    ("Преместваме meeting-а за Monday wait Tuesday сутринта",
     "Преместваме срещата за вторник сутринта.", "Преместваме meeting-а за Tuesday сутринта."),
    ("Резервирай meeting room за Thursday or rather Friday", "Резервирай meeting room за петък.",
     "Резервирай meeting room за Friday."),
    ("Запиши appointment за next Monday actually next Tuesday",
     "Запиши среща за следващата сряда.", "Запиши appointment за next Tuesday."),
    ("Срещата е в Monday, actually no, Tuesday", "Срещата е във вторник.", "Срещата е в Tuesday."),
    ("Не харесвам the design i mean the colors на сайта", "Не харесвам дизайна на сайта.",
     "Не харесвам the colors на сайта."),
    ("Провери branch-а на Петър, wait, на Мартин и го пусни.",
     "Провери клона на Мартин и го пусни.", "Провери branch-а на Мартин и го пусни."),
    # "actually" is usually just a word
    ("Клиентът каза the price is actually fine и подписва утре",
     "Клиентът каза цената е напълно приемлива и подписва утре.",
     "Клиентът каза the price is actually fine и подписва утре."),
    ("Изпрати на Иван съобщение the meeting is actually cancelled и му се обади",
     "Изпрати на Иван съобщение, че срещата е отменена, и му се обади.",
     "Изпрати на Иван съобщение, the meeting is actually cancelled, и му се обади."),
    ("Кажи на екипа че the new feature actually works добре",
     "Кажи на екипа, че новата функция работи добре.",
     "Кажи на екипа, че the new feature actually works добре."),
    ("Напиши му the customer actually likes the design и продължаваме",
     "Напиши му, че клиентът харесва дизайна и продължаваме.",
     "Напиши му, the customer actually likes the design и продължаваме."),
    # and so are "sorry", "excuse me" and "I mean" (recorded BgGPT answers)
    ("Напиши на клиента we are sorry for the delay и прикачи фактурата.",
     "Напиши на клиента: „Съжаляваме за забавянето“ и прикачи фактурата.",
     "Напиши на клиента: „we are sorry for the delay“ и прикачи фактурата."),
    ("Пиши на екипа sorry the server is down и ще го оправим до час",
     "Пиши на екипа, че сървърът е изключен и ще бъде възстановен до час.",
     "Пиши на екипа, sorry the server is down и ще бъде възстановен до час."),
    ("Кажи на Иво че I am really sorry he lost the match и му купи бира",
     "Кажи на Иво, че съм много съжалявам, че той загуби мача и му купи бира.",
     "Кажи на Иво, че I am really sorry he lost the match и му купи бира."),
    ("Напиши please excuse me for a moment и излез от чата",
     "Напиши, моля, извини се за момент и излез от чата.",
     "Напиши, please excuse me for a moment и излез от чата."),
    ("Отговори му I mean it when I say thank you и прати цветя",
     "Отговори му, когато казвам благодаря, и прати цветя.",
     "Отговори му, I mean it when I say thank you, и прати цветя."),
    ("Имаме demo в сряда sorry Friday с клиента", "Имаме демо в петък с клиента.",
     "Имаме demo в Friday с клиента."),
    ("Срещата е в Monday, sorry, Tuesday", "Срещата е във вторник.", "Срещата е в Tuesday."),
    # and so are "no" and "like"
    ("Екранът е like new, батерията също.", "Екранът е нов, батерията също.",
     "Екранът е like new, батерията също."),
    ("Кажи there is no budget за това", "Кажи, че няма бюджет за това.",
     "Кажи, there is no budget за това."),
    ("Кажи they like the design", "Кажи, че харесват дизайна.", "Кажи, they like the design."),
    ("направи um like review на кода", "Направи преглед на кода.", "Направи review на кода."),
    ("направи review review на кода", "Направи преглед на кода.", "Направи review на кода."),
    # an English value taken back in Bulgarian translates nothing (recorded, but for the last)
    ("Прати link-а на manager-а, всъщност на client-а.", "Прати линка на клиента.",
     "Прати link-а на client-а."),
    ("Премести deadline-а на Tuesday, всъщност на Thursday.",
     "Премести крайния срок за четвъртък.", "Премести deadline-а за Thursday."),
    ("Сложи deadline-а на Friday, всъщност на Monday.", "Сложи крайния срок в понеделник.",
     "Сложи deadline-а в Monday."),
    ("Смени password-а на Wi-Fi-а, всъщност на router-а.", "Смени паролата на рутера.",
     "Смени password-а на router-а."),
    ("Смени password-а на laptop-а, не, на server-а.", "Смени паролата на сървъра.",
     "Смени password-а на server-а."),
    ("Насрочи demo-то за next Monday, всъщност за next Friday.",
     "Насрочи демото за следващата сряда.", "Насрочи demo-то за next Friday."),
    ("Прати го на support team-а, sorry, на sales team-а, до обяд.",
     "Прати го на екипа по продажби до обяд.", "Прати го на sales team-а до обяд."),
    ("Сложи login button, всъщност logout button.", "Сложи бутон за изход.",
     "Сложи logout button."),
    # an ordinary "всъщност" or "чакай" that the cleanup dropped takes nothing back (recorded)
    ("Завърших report-а, всъщност снощи, и го пратих на шефа.",
     "Завърших доклада снощи и го изпратих на шефа.",
     "Завърших report-а снощи и го изпратих на шефа."),
    # "sorry" and "I meant" that go on in the middle of a phrase (recorded)
    ("Пиши на Влади hey I meant to tell you the code changed и му прати новия",
     "Пиши на Влади, че кодът се е променил и му прати новия.",
     "Пиши на Влади, hey I meant to tell you the code changed и му прати новия."),
    ("Кажи на Женя good luck and excuse me for being late и тръгвай",
     "Кажи на Женя good luck и извинявай за закъснението и тръгвай.",
     "Кажи на Женя good luck and excuse me for being late и тръгвай."),
    # Bulgarian commas stay out of an English phrase (recorded)
    ("Кажи на касиерката excuse me is this seat free и седни отпред",
     "Кажи на касиерката, моля, дали този стол е свободен и седни отпред.",
     "Кажи на касиерката, excuse me is this seat free и седни отпред."),
    ("Напиши на Йоана please make it shorter и ѝ прикачи текста",
     "Напиши на Йоана, моля, направи го по-кратко, и ѝ прикачи текста.",
     "Напиши на Йоана, please make it shorter, и ѝ прикачи текста."),
    ("Напиши на Йоана please, make it shorter и ѝ прикачи текста",
     "Напиши на Йоана, моля, направи го по-кратко, и ѝ прикачи текста.",
     "Напиши на Йоана, please, make it shorter, и ѝ прикачи текста."),
])
def test_translated_words_come_back(raw, cleaned, expected):
    assert keep_english(raw, cleaned) == expected


@pytest.mark.parametrize("raw, cleaned", [
    # dropped on purpose: a self-correction, a filler
    ("качи го в staging не чакай всъщност в production", "Качи го в production."),
    ("um обади се на мария", "Обади се на Мария."),
    # unclear how much was taken back: a translation beats losing words
    ("добави login page sorry logout", "Добави страница за изход."),
    ("Пиши на Ели it is broken, sorry, we will send another и ѝ звънни",
     "Пиши на Ели, че е счупено, ще изпратим друго и ѝ звънни."),
    ("Напиши на Кирил the meeting is on Monday sorry on Tuesday и го добави в календара",
     "Напиши на Кирил, че срещата е във вторник и го добави в календара."),
    ("Кажи на Поли the plane lands on Monday I meant to say Tuesday и я посрещни",
     "Кажи на Поли, че самолетът каца във вторник и я посрещни."),
    ("Пиши на Гери the cake was delicious sorry for eating it all и ѝ благодари",
     "Пиши на Гери, че тортата беше вкусна и ѝ благодари."),
    # respelled, still English
    ("отвори github actions", "Отвори GitHub Actions."),
    # one language only
    ("обади се на мария утле", "Обади се на Мария утре."),
    ("can you send me the the file", "Can you send me the file?"),
    # Cyrillic to English is the cleanup's own good work
    ("отвори гитхъб и файла report", "Отвори GitHub и файла report."),
])
def test_everything_else_is_left_alone(raw, cleaned):
    assert keep_english(raw, cleaned) == cleaned


def test_the_personal_dictionary_wins():
    raw, cleaned = "обади се на Nikola за budget-а", "Обади се на Никола за бюджета."
    assert keep_english(raw, cleaned, ("Никола Далакчиев",)) == "Обади се на Никола за budget-а."


def test_cleanup_uses_it(monkeypatch):
    monkeypatch.setattr(cleanup, "_call_ollama", lambda *_a: ("Оправи този бъг.", None, 0.1))
    result = cleanup.clean_transcript("оправи този bug", FlowConfig(), EMPTY)
    assert result.text == "Оправи този bug." and not result.used_fallback
