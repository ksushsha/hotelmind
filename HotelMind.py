"""HotelMind — прогноз загрузки отеля.
Запуск: streamlit run HotelMind.py
Рядом с программой должен лежать файл bookings.csv.
Источник: Hotel Booking Demand, Antonio, Almeida, Nunes (CC BY 4.0).
https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/
Для проекта выбраны бронирования городского отеля в Португалии.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="HotelMind", layout="wide")
BLUE, SAGE, SAND = "#415A77", "#4F7568", "#D4C4A8"
DAYS = "Пн Вт Ср Чт Пт Сб Вс".split()
SEGS = {"Онлайн-агентство":"Online TA","Офлайн-агентство":"Offline TA/TO","Напрямую":"Direct","Группа":"Groups","Корпоративный":"Corporate","Бесплатное размещение":"Complementary","Авиакомпания":"Aviation"}
FEATURES = ["lead_time","left","nights","adults","kids","month","is_repeated_guest","previous_cancellations","market_segment","deposit_type"]
def fmt(x):
    return f"{x:,.0f}".replace(",", " ")

# 1. Читаем таблицу из папки программы, даже если терминал открыт в другой папке.
CSV = Path(__file__).with_name("bookings.csv")
if not CSV.is_file():
    st.error("Положите bookings.csv рядом с HotelMind.py и обновите страницу.")
    st.stop()
# При изменении таблицы Streamlit заново обучит модели.
VERSION = CSV.stat().st_mtime_ns

@st.cache_data
def read_data(version):
    d = pd.read_csv(CSV, sep=";", decimal=",")
    # Дата оформления = дата заезда минус срок бронирования.
    d["arrival"] = pd.to_datetime(d.ArrivalDateYear.astype(str)+" "+d.ArrivalDateMonth+" "+d.ArrivalDateDayOfMonth.astype(str),format="%Y %B %d")
    d["booked"] = d.arrival-pd.to_timedelta(d.lead_time,unit="D")
    d["nights"] = d.stays_in_week_nights+d.stays_in_weekend_nights
    d["end"] = d.arrival+pd.to_timedelta(d.nights,unit="D")
    d["status"] = pd.to_datetime(d.ReservationStatusDate)
    d["kids"] = d.children.fillna(0)+d.babies
    d["month"] = d.arrival.dt.month
    d["cancel"] = d.ReservationStatus.eq("Canceled")
    d["stay"] = d.ReservationStatus.eq("Check-Out")
    return d


# 2. Прогноз на неделю для уже оформленных броней.
def encode(d):
    # Категории превращаем в отдельные столбцы из нулей и единиц.
    return pd.get_dummies(d[FEATURES],columns=FEATURES[-2:],dtype=int)

@st.cache_resource
def weekly_forest(version):
    d = read_data(version)
    # Снимок на начало понедельника недели заезда.
    d["left"] = d.arrival.dt.day_of_week
    monday = d.arrival-pd.to_timedelta(d.left,unit="D")
    active = (d.booked<monday) & (~d.cancel | (d.status>=monday))
    a = d[active & (d.arrival<"2016-12-26") & (d.status<"2017-01-01")]
    X = encode(a)
    model = RandomForestClassifier(n_estimators=80,min_samples_leaf=18,max_depth=12,random_state=42,n_jobs=2)
    model.fit(X,a.cancel)
    return model, X.columns


def counts(d, dates, weights):
    """Каждый день считаем заезды, выезды и занятые на ночь номера."""
    result = []
    for day in dates:
        arrivals = weights[d.arrival == day].sum()
        departures = weights[d.end == day].sum()
        occupied = weights[(d.arrival <= day) & (day < d.end)].sum()
        result.append([arrivals, departures, occupied])
    return np.array(result)


@st.cache_data
def week(start, version):
    d = read_data(version)
    dates = pd.date_range(start,periods=7)
    known = d[(d.booked<start)&(d.arrival<=dates[-1])&(d.end>=start)]
    # Уже заехавших учитываем с весом 1. Для будущих заездов исключаем известные отмены.
    live = known[((known.arrival<start)&known.stay) |
                 ((known.arrival>=start)&(~known.cancel | (known.status>=start)))].copy()
    live["left"] = (live.arrival-start).dt.days
    live["risk"] = 0.
    future = live.left>=0
    if future.any():
        model, columns = weekly_forest(version)
        x = encode(live[future]).reindex(columns=columns, fill_value=0)
        live.loc[future, "risk"] = model.predict_proba(x)[:, 1]
    base = counts(live, dates, 1-live.risk)
    lost = counts(live, dates, live.risk)[:,2]
    # Для поздних броней берём среднее за восемь предыдущих недель.
    extra = []
    for n in range(1,9):
        old = dates-pd.Timedelta(weeks=n)
        late = d[d.stay & (d.booked>=old[0]) & (d.arrival<=old[-1])]
        extra.append(counts(late,old,pd.Series(1,index=late.index)))
    # Факт нужен для проверки и не участвует в прогнозе.
    actual = d[d.stay & (d.arrival<=dates[-1]) & (d.end>=start)]
    fact = counts(actual,dates,pd.Series(1,index=actual.index))
    return base, np.mean(extra,axis=0),lost,fact

def chart(fig,height=285):
    fig.update_layout(height=height,margin=dict(t=32,l=56,r=24,b=48),paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",font=dict(color="#24384c",family="Segoe UI"),
        legend=dict(orientation="h",y=-.18),hovermode="closest",separators=", ",
        hoverlabel=dict(bgcolor="#ffffff",bordercolor="#415A77",font_color="#14283e"))
    fig.update_yaxes(gridcolor="#E9E7E1",zeroline=False)
    fig.update_xaxes(automargin=True, tickfont_color="#24384c")
    fig.update_yaxes(automargin=True, tickfont_color="#24384c")
    # Старые версии передают неизвестный width в Plotly и выводят предупреждение.
    from inspect import signature
    size = {"width":"stretch"} if "width" in signature(st.plotly_chart).parameters else {"use_container_width":True}
    st.plotly_chart(fig,config={"displayModeBar":False},theme=None,**size)

def metrics(labels,values):
    for col,name,val in zip(st.columns(len(labels)),labels,values):
        col.metric(name,val,border=True)


# 3. Риск при создании брони. Недельный прогноз использует отдельный лес.
BOOK_FEATURES = ["lead_time","nights","adults","kids","month","is_repeated_guest",
                 "previous_cancellations","market_segment","history","weekday","local",
                 "meal","reserved_room_type","customer_type","origin","source"]
CATEGORIES = ["market_segment","meal","reserved_room_type","customer_type","origin","source"]

def booking_matrix(frame):
    return pd.get_dummies(frame[BOOK_FEATURES], columns=CATEGORIES, dtype=int)

@st.cache_resource
def booking_forest(version):
    data = read_data(version)
    a = data[data.lead_time.between(0,120) & (data.booked >= "2015-07-01") &
             (data.booked < "2016-09-01") & (data.status < "2017-01-01")].copy()
    a["origin"] = a.country.fillna("unknown")
    a["source"] = a.agent.astype(object).fillna("unknown").astype(str)
    a["local"] = a.country.eq("PRT").astype(int)
    a["history"] = a.previous_bookings_not_canceled.gt(0).astype(int)
    a["weekday"] = a.arrival.dt.day_of_week
    x = booking_matrix(a)
    forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=12,
                                    max_depth=14, random_state=42, n_jobs=2)
    forest.fit(x,a.cancel)
    options = {k:a[k].value_counts().index.tolist() for k in CATEGORIES}
    return forest, x.columns, options

# В архиве категории обезличены. Названия используются только для отображения.
ROOMS = {"A":"Стандарт", "B":"Стандарт плюс", "C":"Студия", "D":"Улучшенный",
         "E":"Делюкс", "F":"Семейный", "G":"Люкс", "P":"Особая категория"}

def room_name(code):
    return f"{code} — {ROOMS.get(code, 'Другая категория')}"

def booking_page(start):
    forest, fields, options = booking_forest(VERSION)
    st.write("Оценка риска при оформлении новой брони")
    st.caption("Выберите дату заезда в указанной неделе. Дату оформления приложение рассчитает по сроку бронирования.")
    a,b,c = st.columns(3)
    day = a.selectbox("Заезд",range(7),format_func=lambda i:f"{DAYS[i]}, {start+pd.Timedelta(days=i):%d.%m}")
    date = start + pd.Timedelta(days=day)
    lead = b.number_input("Дней до заезда при оформлении",0,120,30)
    nights = c.number_input("Ночей",1,60,3)
    adults = a.number_input("Взрослых",1,10,2)
    kids = b.number_input("Детей",0,10,0)
    room = c.selectbox("Категория номера",options["reserved_room_type"],format_func=room_name)
    # Для остальных признаков сохраняем исходные значения формы.
    prev, repeat, past = 0, False, False
    seg, source = "Онлайн-агентство", "unknown"
    meal, kind, origin = options["meal"][0], options["customer_type"][0], options["origin"][0]
    row = [lead,nights,adults,kids,date.month,int(repeat),prev,SEGS[seg],int(past),
           date.day_of_week,int(origin=="PRT"),meal,room,kind,origin,source]
    x = booking_matrix(pd.DataFrame([row],columns=BOOK_FEATURES)).reindex(columns=fields,fill_value=0)
    risk = forest.predict_proba(x)[0,1]
    st.metric("Вероятность отмены",f"{risk:.1%}".replace(".",","),border=True)
    st.progress(float(risk))
    st.caption(f"Оформление {(date-pd.Timedelta(days=lead)):%d.%m.%Y} · Заезд {date:%d.%m.%Y} · Выезд {(date+pd.Timedelta(days=nights)):%d.%m.%Y}")

# 4. Страницы приложения.
def analytics_page():
    d = read_data(VERSION)
    period = st.radio("Период", ["Календарь 2025", "Весь архив"], horizontal=True)
    if period == "Календарь 2025":
        # Тот же сдвиг на целые недели, что и в плане отеля.
        d = d.assign(arrival=d.arrival + SHIFT)
        d = d[d.arrival.dt.year == 2025]
        st.caption("Январь — 28 августа 2025 · учебный календарь по дате заезда")
    else:
        st.caption("Все бронирования · распределение по месяцам за все годы")
    metrics(["Бронирования","Проживания","Отмены","Неявки"],[fmt(len(d)),fmt(d.stay.sum()),fmt(d.cancel.sum()),fmt((~d.stay & ~d.cancel).sum())])
    st.subheader("Бронирования по месяцам")
    month=d.groupby([d.arrival.dt.month,"ReservationStatus"]).size().unstack(fill_value=0)
    months = "Янв Фев Мар Апр Май Июн Июл Авг Сен Окт Ноя Дек".split()
    fig=go.Figure()
    for key,name,c in zip(["Check-Out","Canceled","No-Show"],["Проживания","Отмены","Неявки"],[BLUE,SAND,SAGE]):
        fig.add_bar(x=[months[n-1] for n in month.index],y=month[key],name=name,marker_color=c,hovertemplate="%{x} · "+name+"<br>%{y:,.0f}<extra></extra>")
    chart(fig.update_layout(barmode="stack"))
    group=st.selectbox("Структура бронирований",["Канал продаж","Тип номера","Число гостей"])
    if group == "Канал продаж":
        field = d.market_segment.map({v:k for k,v in SEGS.items()}).fillna("Не указан")
    elif group == "Тип номера":
        field = d.reserved_room_type.map(room_name)
        st.caption("Названия категорий условные. Буквы соответствуют кодам в таблице.")
    else:
        field = (d.adults + d.kids).astype(int)
    g=field.value_counts().sort_values()
    bars = go.Figure(go.Bar(x=g.values, y=g.index.astype(str), orientation="h",
        marker_color=SAGE, text=[fmt(n) for n in g.values], textposition="outside",
        textfont_color="#1b263b", cliponaxis=False, hovertemplate="%{y}<br>Бронирований: %{text}<extra></extra>"))
    bars.update_yaxes(type="category")
    bars.update_xaxes(range=[0,g.max()*1.23],tickformat=",.0f")
    chart(bars,max(320,len(g)*36+95))


# Переносим недели архива на календарь 2025 года с сохранением дней недели.
SHIFT = pd.Timestamp("2025-03-31") - pd.Timestamp("2017-04-03")


def forecast_page(start, planning):
    with st.expander("Параметры отеля и стоимость смен",expanded=planning):
        st.caption("Учебные нормативы и цены в рублях. Изменения применяются к обеим страницам.")
        a,b,c=st.columns(3)
        def number(col,label,key,val):
            settings = st.session_state.setdefault("settings", {})
            if key not in st.session_state:
                st.session_state[key] = settings.get(key,val)
            settings[key] = col.number_input(label,0 if key in ["maids","admins","current"] else 1,key=key)
            return settings[key]
        rooms=number(a,"Номеров","rooms",379)
        rate=number(b,"Цена ночи, ₽","rate",9000)
        hours=number(c,"Часов в смене","hours",8)
        clean=number(a,"После выезда, мин","clean",40)
        current=number(b,"Текущая уборка, мин","current",15)
        ops=number(c,"Операций за смену","ops",30)
        maids=number(a,"Смен горничных в день","maids",10)
        admins=number(b,"Смен администраторов","admins",4)
        maid_cost=number(a,"Смена горничной, ₽","mc",3500)
        desk_cost=number(b,"Смена администратора, ₽","ac",4000)
    base,extra,lost,fact=week(start - SHIFT, VERSION)
    arrivals,departures,demand=(base+extra).T
    occupied=np.minimum(rooms,demand)
    # Полная уборка после выезда и текущая уборка при продолжении проживания.
    maid_shifts=np.ceil((departures*clean+np.maximum(0,demand-arrivals)*current)/(60*hours)).astype(int)
    # Каждый заезд и выезд — одна операция на стойке. Округляем смены вверх.
    desk_shifts=np.ceil((arrivals+departures)/ops).astype(int)
    extra_maids,extra_desk=np.maximum(0,maid_shifts-maids),np.maximum(0,desk_shifts-admins)
    extra_cost=extra_maids*maid_cost+extra_desk*desk_cost
    dates=[f"{day} {(start+pd.Timedelta(days=i)):%d.%m}" for i,day in enumerate(DAYS)]
    if (demand>rooms).any():
        st.warning("Спрос превышает номерной фонд. Загрузка и выручка ограничены вместимостью. Расчёт смен учитывает весь спрос.")
    planned_day = maids * maid_cost + admins * desk_cost
    payroll = 7 * planned_day + extra_cost.sum()
    revenue = occupied.sum() * rate
    if not planning:
        metrics(["Средняя загрузка","Заезды","Выезды","Выручка за неделю"],[f"{occupied.mean()/rooms:.1%}",fmt(arrivals.sum()),fmt(departures.sum()),f"{occupied.sum()*rate/1e6:.2f} млн ₽"])
        a,b=st.columns([2.2,1])
        with b:
            sel=st.selectbox("День недели",dates,index=int(np.argmax(extra_cost if extra_cost.sum() else demand)))
            i=dates.index(sel)
            with st.container(border=True):
                for label,value in zip(["Занято номеров","Заезды","Выезды","Смен горничных","Смен на стойке"],[occupied[i],arrivals[i],departures[i],maid_shifts[i],desk_shifts[i]]):
                    st.write(f"{label}　 **{fmt(value)}**")
        with a:
            st.subheader("Загрузка отеля")
            chart(go.Figure(go.Bar(x=DAYS,y=occupied/rooms,text=[f"{n/rooms:.0%}" for n in occupied],textposition="outside",textfont_color="#1b263b",hovertemplate="%{x} · Загрузка %{text}<extra></extra>",marker_color=[BLUE if j==i else "#A9BCCB" for j in range(7)])).update_yaxes(range=[0,1.15],tickformat=".0%"),305)
        st.write(f"**{sel}** · Дополнительно нужно смен горничных — {extra_maids[i]}, администраторов — {extra_desk[i]}. Стоимость — {fmt(extra_cost[i])} ₽." if extra_cost[i] else f"**{sel}** · Запланированных смен достаточно.")
    else:
        metrics(["Выручка, ₽","План смен, ₽","Доп. смены, ₽"],
                [fmt(revenue),fmt(7*planned_day),fmt(extra_cost.sum())])
        metrics(["Под риском отмен, ₽","Все смены, ₽","После оплаты смен, ₽"],
                [fmt(lost.sum()*rate),fmt(payroll),fmt(revenue-payroll)])
        st.caption("Выручка зависит от занятых номеров и тарифа. Из неё вычтена только оплата смен горничных и администраторов. Другие расходы отеля не учтены.")
        st.caption("Норма операций влияет на число смен на стойке. Расходы сверх плана появляются только при нехватке смен. Риск отмен уже учтён в выручке.")
        table=pd.DataFrame({"Дата":dates,"Заезды":arrivals.round().astype(int),"Выезды":departures.round().astype(int),"Занято":occupied.round().astype(int),"Загрузка, %":(occupied/rooms*100).round(1),"Горничные":maid_shifts,"Стойка":desk_shifts,"Доп. уборка":extra_maids,"Доп. стойка":extra_desk,"Доп. расходы, ₽":extra_cost,"Выручка, ₽":(occupied*rate).round().astype(int)})
        table["Все смены, ₽"] = planned_day + extra_cost
        table["После оплаты смен, ₽"] = table["Выручка, ₽"] - table["Все смены, ₽"]
        st.dataframe(table,hide_index=True,width="stretch")
        st.download_button("Скачать план в CSV",table.to_csv(index=False,sep=";",decimal=",").encode("utf-8-sig"),"HotelMind.csv","text/csv")
        st.subheader("Проверка на архивных данных")
        st.caption("Факт взят из соответствующей недели архива. В таблице и на графике показаны даты учебного календаря.")
        j=st.radio("Показатель",["Заезды","Выезды","Занятые номера"],horizontal=True,index=2)
        k=["Заезды","Выезды","Занятые номера"].index(j)
        pred=(base+extra)[:,k]
        fig=go.Figure()
        for y,name,color in [(pred,"Прогноз",BLUE),(fact[:,k],"Факт",SAGE)]:
            fig.add_scatter(x=dates,y=y,mode="lines+markers",name=name,line_color=color)
        chart(fig)
        st.write(f"Средняя абсолютная ошибка за день — {abs(pred-fact[:,k]).mean():.1f}. Проверка до ограничения вместимости.")
        st.dataframe(pd.DataFrame({"Дата":dates,"Известные брони":base[:,k],"Поздние брони":extra[:,k],"Прогноз":pred,"Факт":fact[:,k]}).round(1),hide_index=True)
    with st.expander("Как получен прогноз"):
        st.write("На начало понедельника учитываем проживающих и действующие брони с весом 1 минус риск отмены. Для ещё не поступивших броней берём средний вклад состоявшихся поздних заказов за 8 предыдущих недель по дням недели. Неявки отдельно не прогнозируем.")
        st.write("Одна бронь занимает один номер с ночи заезда до утра выезда. Смены горничных рассчитываем по минутам уборки после выезда и при продолжающемся проживании. Для стойки делим сумму заездов и выездов на норму. Смены округляем вверх, остальные итоги считаем до округления.")
        st.caption("Архив содержит итоговые поля, поэтому восстановление прошлых состояний приблизительно. Прогноз не проверялся на фактических данных московского отеля.")



def main():
    st.html("""<style>
    .stApp, [data-testid=stHeader]{background:#f6f4ee;color:#0d1b2a;color-scheme:light}
    [data-testid=stSidebar]{background:#0d1b2a;min-width:255px}
    [data-testid=stSidebar] *{color:#f4f1de}
    [data-testid=stSidebar] [role=radiogroup] label{padding:10px 12px;border-radius:8px;width:100%}
    [data-testid=stSidebar] [role=radiogroup] label:has(input:checked){background:#30445c}
    [data-testid=stSidebar] [role=radiogroup] label>div:first-child{display:none}
    .brand{font:34px Georgia;letter-spacing:-1px;margin-bottom:32px}
    .stMainBlockContainer{max-width:1280px;padding-top:3.8rem}
    .stMain h1{font:normal 36px Georgia;color:#0d1b2a}
    .stMain h3{font-size:18px;color:#1b263b}
    .stMain [data-testid=stVerticalBlockBorderWrapper],.stMain [data-testid=stMetric]{background:#fffefa;border-radius:14px}
    [data-testid=stMetricLabel], [data-testid=stMetricLabel] *, [data-testid=stMetric] label *{color:#41536a!important;opacity:1!important;font-weight:500}
    [data-testid=stMetricValue] *{color:#1b263b!important}
    [data-testid=stMetricValue]{font:normal 30px Georgia;color:#1b263b}
    .stMain [data-testid=stCaptionContainer]{color:#536578}
    .stMain [data-testid=stWidgetLabel]{color:#1b263b}
    .stMain [data-testid=stPlotlyChart]{background:#fffefa;border-radius:12px;padding:0}
    .stMain details > summary, .stMain details[open] > summary,
    .stMain [data-testid="stExpander"] summary:hover {background:#e5eaf0!important;color:#14283e!important;border-radius:9px}
    .stMain summary *, .stMain [role=radiogroup] label *,
    .stMain [data-testid="stCheckbox"] label p, .stMain [data-testid="stWidgetLabel"] p {
        color:#14283e!important;opacity:1!important;-webkit-text-fill-color:#14283e!important}
    .stMain [role=radiogroup] label {padding:6px 12px;border:1px solid #becad5;border-radius:9px;background:#fffefa}
    .stMain [role=radiogroup] label:has(input:checked) {background:#dce7f1;border-color:#415a77}
    .stMain [role=radiogroup] label:has(input:checked) p {font-weight:650}
    .stMain [data-testid="stCaptionContainer"] p {color:#465a6d!important}
    .stMain [data-testid="stExpander"] details {border:1px solid #cad3db;border-radius:10px}
    </style>""")
    pages=["Главная","Аналитика","Прогноз отмены","Планирование"]
    starts=pd.date_range("2017-04-03","2017-08-21",freq="W-MON") + SHIFT
    with st.sidebar:
        st.html('<div class="brand">HotelMind</div>')
        page=st.radio("Раздел",pages,label_visibility="collapsed")
        st.divider()
        start=st.selectbox("Неделя прогноза",list(starts),index=12,format_func=lambda x:f"{x:%d.%m} — {x+pd.Timedelta(days=6):%d.%m.%Y}")
    if page != "Аналитика":
        st.caption("HOTELMIND   /   МОСКВА     ·     "+f"{start:%d.%m} — {start+pd.Timedelta(days=6):%d.%m.%Y}")
    st.title("Прогноз на неделю" if page==pages[0] else page)
    if page == "Аналитика":
        analytics_page()
    elif page == "Прогноз отмены":
        booking_page(start)
    else:
        forecast_page(start, planning=(page == "Планирование"))


if __name__ == "__main__":
    main()
