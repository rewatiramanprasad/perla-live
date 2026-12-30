"""Common Hindi words in Roman letters that the first word lists missed."""

from __future__ import annotations


def _table(lines: str) -> dict[str, str]:
    pairs = (entry.split() for line in lines.strip().splitlines() for entry in line.split(","))
    return {pair[0]: pair[1] for pair in pairs if pair}


# None of these is an English word, so one of them is enough to call a clause Hindi
MORE_HINDI_WORDS = _table("""
hua हुआ, huye हुए, huyi हुई, honge होंगे, thhe थे, rahega रहेगा, rahegi रहेगी, rahenge रहेंगे
bukhar बुखार, dawai दवाई, bimar बीमार, bimaar बीमार, ilaaj इलाज, sehat सेहत, thakan थकान
naukri नौकरी, paisa पैसा, paise पैसे, mehnat मेहनत, kharcha खर्चा, kharch खर्च, kamai कमाई, bachat बचत
tankhwah तनख्वाह, kiraya किराया, kiraaya किराया, udhaar उधार, nuksan नुकसान, nuksaan नुकसान, fayda फ़ायदा, faayda फ़ायदा
gaana गाना, gaane गाने, khaana खाना, peena पीना, doodh दूध, sabzi सब्ज़ी, chawal चावल, meetha मीठा, namak नमक, mirch मिर्च
nashta नाश्ता, bhookh भूख, pyaas प्यास, doston दोस्तों, dukaan दुकान, dukan दुकान, kapde कपड़े, kitaab किताब, kitab किताब, kagaz कागज़
taqat ताकत, takat ताकत, galti गलती, zor ज़ोर, awaaz आवाज़, awaz आवाज़, baarish बारिश, garmi गर्मी, sardi सर्दी
thand ठंड, thanda ठंडा, parivaar परिवार, parivar परिवार, bachcha बच्चा, bachche बच्चे, baccha बच्चा, bacche बच्चे
ladka लड़का, ladki लड़की, logon लोगों, zindagi ज़िंदगी, dukh दुख, pareshan परेशान, pareshani परेशानी, sapne सपने
raasta रास्ता, gaadi गाड़ी, gadi गाड़ी, dimaag दिमाग, dimag दिमाग, haath हाथ, aankh आँख, aankhen आँखें
bharosa भरोसा, yakeen यकीन, umeed उम्मीद, ummeed उम्मीद, intezaar इंतज़ार, intezar इंतज़ार, zaroorat ज़रूरत, zarurat ज़रूरत
zaruri ज़रूरी, zarur ज़रूर, asaan आसान, aasaan आसान, seedha सीधा, seedhe सीधे, dugna दुगना, aksar अक्सर
dobara दोबारा, dubara दोबारा, pehla पहला, pehli पहली, doosra दूसरा, dusra दूसरा, doosri दूसरी, dusri दूसरी, doosre दूसरे, dusre दूसरे
teesra तीसरा, teesri तीसरी, aakhri आखिरी, akhri आखिरी, aakhir आखिर, shuruaat शुरुआत, achanak अचानक, zyadatar ज़्यादातर
seekhenge सीखेंगे, sikhna सीखना, padhai पढ़ाई, dekhte देखते, dekhenge देखेंगे, dekhunga देखूँगा, dekhungi देखूँगी, samajhte समझते
sochte सोचते, poochho पूछो, chalegi चलेगी, chalao चलाओ, milega मिलेगा, milegi मिलेगी, milenge मिलेंगे, likhunga लिखूँगा, likhungi लिखूँगी
jaayega जाएगा, jaayegi जाएगी, jaate जाते, jaata जाता, jaati जाती, jaunga जाऊँगा, jaungi जाऊँगी, ayega आएगा, aaunga आऊँगा, aaungi आऊँगी
rehna रहना, rehta रहता, rehti रहती, rehte रहते, lagega लगेगा, banega बनेगा, bataunga बताऊँगा, bataungi बताऊँगी
kijiye कीजिए, dijiye दीजिए, lijiye लीजिए, bataiye बताइए, boliye बोलिए, suniye सुनिए, dekhiye देखिए, chaho चाहो
paata पाता, paati पाती, paate पाते, paaya पाया, tujhe तुझे, hamein हमें, unhe उन्हें, unhein उन्हें, inhe इन्हें
usse उससे, jisse जिससे, isliye इसलिए, islie इसलिए, kyonki क्योंकि, jaise जैसे, jaisa जैसा, jaisi जैसी
waisa वैसा, aise ऐसे, aisa ऐसा, aisi ऐसी, itna इतना, itni इतनी, itne इतने, utna उतना, jitna जितना, jitne जितने, keval केवल
bohat बहुत, dono दोनों, teeno तीनों, vahan वहाँ, jahan जहाँ, jaha जहाँ, baahar बाहर, saamne सामने, samne सामने
peeche पीछे, piche पीछे, aage आगे, dwara द्वारा, dhanyavad धन्यवाद, maafi माफ़ी, sawaal सवाल, sawal सवाल, jawaab जवाब, jawab जवाब
udaharan उदाहरण, shabd शब्द, vaakya वाक्य, kahani कहानी, baaten बातें, cheez चीज़, cheezein चीज़ें, cheezen चीज़ें
tareeka तरीका, tarah तरह, wajah वजह, farak फ़र्क, farq फ़र्क, hissa हिस्सा, hisse हिस्से, bhul भूल, dhyaan ध्यान, naam नाम
jagah जगह, duniya दुनिया, sheher शहर, shehar शहर, gaon गाँव, gyarah ग्यारह, barah बारह, chalis चालीस, pachas पचास, pachaas पचास, karod करोड़
achchha अच्छा, achhi अच्छी, achi अच्छी, acchi अच्छी, acche अच्छे, achhe अच्छे, bura बुरा, lambi लंबी, zaraa ज़रा
baitho बैठो, baithna बैठना, badlo बदलो, badalna बदलना, chuno चुनो, ginti गिनती, barabar बराबर, asli असली, nakli नकली, kaccha कच्चा
kisko किसको, kiska किसका, kiski किसकी, kiske किसके, jiska जिसका, jiski जिसकी, jiske जिसके, jisko जिसको, jismein जिसमें
tere तेरे, humara हमारा, humari हमारी, humare हमारे, voh वह
halka हल्का, halki हल्की, halke हल्के, ghoomte घूमते, ghoomna घूमना, ghumna घूमना, kaamyaab कामयाब, kamyab कामयाब, hoge होगे, aadat आदत
aaram आराम, baaki बाकी, baki बाकी, uthna उठना, uthte उठते, utho उठो, samjhenge समझेंगे, kharidte खरीदते, kharidna खरीदना, kharida खरीदा
lagane लगाने, rupaye रुपये, rupay रुपये, nikalna निकलना, nikalta निकलता, nikalti निकलती, nikalte निकलते, nikla निकला, pahunchna पहुँचना, pahunch पहुँच
pahunche पहुँचे, pahuncha पहुँचा, sunte सुनते, padhta पढ़ता, padhti पढ़ती, padhte पढ़ते, likhta लिखता, likhti लिखती, likhte लिखते, khate खाते
khati खाती, peete पीते, sote सोते, baithte बैठते, banata बनाता, banati बनाती, banate बनाते, bhejte भेजते, kehna कहना, kehta कहता
kehti कहती, kehte कहते, kaho कहो, kahte कहते, kahna कहना, rakhte रखते, rakhta रखता, rakhti रखती, sunao सुनाओ, dikhta दिखता
dikhti दिखती, dikhte दिखते, samjhana समझाना, samjhaya समझाया, karwana करवाना, bhoolte भूलते, badhao बढ़ाओ, jeetna जीतना, haarna हारना
""")

# English words, names or brands too: changed only inside a clause that is already Hindi
MORE_HOMOGRAPHS = _table("""
hone होने, beech बीच, bana बना, bani बनी, varna वरना, tera तेरा, teri तेरी, paya पाया, adha आधा, dil दिल, dard दर्द
garam गरम, roti रोटी, bazaar बाज़ार, rasta रास्ता, safar सफ़र, zara ज़रा, sapna सपना, khush खुश, himmat हिम्मत
na ना, tarika तरीका, desh देश, lamba लंबा, badal बदल, crore करोड़
aa आ, kha खा, ya या, lo लो, bache बचे, chale चले, khata खाता, sona सोना
ulta उल्टा, dawa दवा, barish बारिश, hui हुई, buri बुरी, kis किस, isse इससे
""")
