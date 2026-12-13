export const telegramURL = "https://t.me/abdelkareemnns"

export function TelegramNote({ en }: { en: boolean }) {
  const link = <a href={telegramURL} hrefLang="ar">{en ? "Telegram" : "تيليجرام"}</a>
  return en
    ? <p>I think out loud in Arabic on {link}. Sometimes I share a question before I have an answer.</p>
    : <p>بفكّر بصوت عالي على {link}. ساعات بكتب السؤال قبل ما ألاقي له إجابة.</p>
}
