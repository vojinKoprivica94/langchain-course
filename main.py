from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from langchain-course!")
    information = """Ilon Riv Mask (engl. Elon Reeve Musk; Pretorija, 28. jun 1971) je južnoafričko-američki preduzetnik i inženjer.[9][10][11] Osnivač je, direktor i glavni inženjer/dizajner kompanije Spejs eks;[12] saosnivač, direktor i dizajner proizvoda u kompaniji Tesla;[13] saosnivač i direktor Neuralinka; i saosnivač Pejpala. U decembru 2016. zauzeo je 21. mesto na Forbsovoj listi najmoćnijih ljudi sveta.[14] Od januara 2019. godine, njegovo neto bogatstvo procenjeno je na 21,4 milijardi dolara, a 2018. godine bio je na 54. mestu na Forbsovoj listi najbogatijih ljudi na svetu.[15] Od januara 2021. godine, zauzeo je 1. mesto najbogatijih ljudi na svetu.[16] Godine 2025. je to mesto izgubio od Larija Elisona.

    Rođen je i odrastao u Pretoriji u Južnoafričkoj Republici, a preselio se u Kanadu kad je imao 17 godina, kako bi se školovao na Univerzitetu Kvins u Kingstonu. Dve godine kasnije, prebačen je na Univerzitet Pensilvanije, gde je diplomirao ekonomiju u Varton školi i fiziku na Fakultetu za umetnost i nauku. Godine 1995. započeo je doktorske studije iz primenjene fizike i nauka o materijalima na Univerzitetu Stanford, ali je odustao nakon 2 dana kako bi započeo preduzetničku karijeru. Kasnije je osnovao softversku kompaniju Zip2, koju je 1999. godine kupio Compaq za 340 miliona dolara. Mask je tada osnovao X.com, internet banku, koja je spojena sa Confinity 2000. godine, a kasnije te godine je postala Pejpal. Ibej je kupio Pejpal u oktobru 2002. godine za 1,5 milijardi dolara.[17][18][19][20]

    Maja 2002. godine, Mask je osnovao aeronautičku kompaniju Spejs eks, čiji je direktor i glavni dizajner. Pomogao je u finansiranju kompanije Tesla motors, proizvođača električnih vozila i solarnih panela, a 2003. godine postao je njen direktor i arhitekta proizvoda. Inspirisao je stvaranje SolarCity-a 2006. godine. Mask je 2015. godine suosnovao OpenAI, neprofitnu istraživačku kompaniju koja ima za cilj promovisanje prijateljske veštačke inteligencije. Jula 2016. godine, suosnovao je Neuralink, neurotehnološku kompaniju fokusiranu na razvoj interfejsa između mozga i računara, i njen je glavni izvršni direktor. Decembra 2016. godine, Mask je osnovao The Boring Company, kompaniju za izgradnju infrastrukture i tunela.

    Osim ovih poslova, osmislio je super-brzi transportni sistem poznat pod nazivom Hajperlup, a predložio je vertikalno uzletanje i sletanje supersoničnih aviona sa električnim propulzijama ventilatora, poznatim kao Maskov električni mlaz.[21][22] Mask je izjavio da je njegova vizija da promeni svet i čovečanstvo smanjivanjem globalnog zagrevanja, korišćenjem održive energije[23] i smanjivanje rizika „ljudskog istrebljenja” kolonizacijom Marsa.[24]

    Kupio je Tviter oktobra 2022. za 44 milijarde dolara.[25]

    Biografija
    Detinjstvo
    Mask je rođen 28. juna 1971. godine u Pretoriji, gradu provincije Transval u Južnoafričkoj Republici[26] kao sin kanadskog modela i nutricioniste Meje Mask i Erola Maska - južnoafričkog elektromehaničara, pilota i mornara. Ima mlađeg brata Kimbala (rođenog 1972. godine) i mlađu sestru Tosku (rođenu 1974. godine).[27][28][29] Baka sa očeve strane bila je Britanka, a deda sa majčine strane bio je Amerikanac iz Minesote.[30] Nakon razvoda roditelja 1980. godine, uglavnom je živeo sa ocem u predgrađu Pretorije,[31] kojeg je Mask izabrao dve godine nakon što su se njegovi roditelji rastali, ali sada kaže da je to bila greška.[32] Kao odrasla osoba, prekinuo je sve odnose sa ocem, kojeg naziva „užasnim ljudskim bićem”.[32] Ima polusestru[31] i polubrata.[33]

    Tokom detinjstva bio je strastven čitalac.[34] Sa deset godina razvio je interesovanje za računare uz Komodor VIC-20.[35] Samostalno je naučio programiranje sa 10 godina, a do 12. godine prodao je video-igru, koju je nazvao Blastar, magazinu PC and Office Technology za oko 500 američkih dolara.[36][37] Verzija ove igre dostupna je na internetu.[36][38][39] U detinjstvu je čitao ciklus knjiga Ajzaka Asimova, Zadužbina, iz kojih je izvukao poruku da „treba pokušati preduzeti niz akcija koje bi mogle produžiti civilizaciju, smanjiti mogućnost dolaska mračnog doba i smanjiti dužinu trajanja mračnog doba ako ono postoji”.[32]

    Mask je bio teško zlostavljan tokom detinjstva[32] i jednom je bio hospitalizovan kada ga je grupa dečaka bacila niz stepenice, a zatim tukla sve dok nije izgubio svest.[34][40]

    Pohađao je osnovnu i srednju školu u Pertoriji.[40] Iako je Maskov otac insistirao da Ilon ide na fakultet u Pretoriji, Mask je bio odlučan da se preseli u SAD. Kako navodi: „Sećam se da sam razmišljao i video da je Amerika mesto gde su velike stvari moguće, više nego bilo koja druga zemlja na svetu”.[41] Znao je da će iz Kanade lako stići u SAD, te se juna 1989. godine, sa sedamnaest godina,[42] preselio u Kanadu gde je dobio kanadsko državljanstvo preko svoje majke.[43][44]

    Obrazovanje
    Sa sedamnaest godina preselio se u Kanadu kako bi pohađao Univerzitet Kvins u Kingstonu, Ontario, te je tako izbegao obaveznu službu u južnoafričkoj vojsci. Prebacio se na Univerzitet Pensilvanije 1992. godine, gde je diplomirao fiziku i ekonomiju.[34][45]

    Preselio se u Kaliforniju 1995. godine i tamo počeo doktorsku disertaciju iz oblasti primenjene fizike i nauke o materijalima na Univerzitetu Stanford koju je napustio dva dana kasnije da bi otpočeo svoju preduzetničku karijeru iz oblasti interneta, održivih energija i svemira.[37][46] Dobio je američko državljanstvo 2002. godine.[47][48]

    """

    summary_template = """given the information {information} about a person I want you to create
    1. A short summary
    2. two interesting facts about them"""

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )
    
    # llm = ChatAnthropic(
    # model="claude-haiku-5-5",
    # max_tokens=1024,
    # timeout=None,
    # max_retries=2,
    # )
    
    llm = ChatOllama(temperature=0, model="gemma3:270m")
    
    chain = summary_prompt_template | llm 
    # left to right: koristimo formatiran summary da prosledimo llm-u 
    response = chain.invoke(input={"information": information})
    print(response.content)

if __name__ == "__main__":
    main()
