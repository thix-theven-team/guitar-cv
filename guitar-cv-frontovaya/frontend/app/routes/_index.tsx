import { useEffect, useRef, useState } from "react";
import { IconLoader2 } from "@tabler/icons-react";
import { APP_TITLE } from "@/lib/app-config";
import { input } from "node_modules/zod/index.cjs";

export function meta() {
  return [
    { title: APP_TITLE },
    { name: "description", content: "Превратим ваше видео игры на гитаре в midi-формат" },
  ];
}

/* ------------------------------------------------------------------ */
/*  Конфиг API                                                         */
/* ------------------------------------------------------------------ */

const API_BASE = "http://127.0.0.1:8000/api/v1";
const POLL_INTERVAL_MS = 2000;

type Status = "idle" | "ready" | "loading" | "generating" | "done" | "error";

const ACCEPT = [".mp4", ".mkv", ".webm", ".mov", ".avi", ".wmv"];

/** Статусы бэкенда, означающие успешное завершение конвертации. */
const FINAL_OK = new Set(["ready", "completed", "done", "success", "finished"]);
/** Статусы бэкенда, означающие провал конвертации. */
const FINAL_FAIL = new Set(["failed", "error", "cancelled", "canceled", "rejected"]);

/* ------------------------------------------------------------------ */
/*  Хелперы                                                            */
/* ------------------------------------------------------------------ */

function safeJson(text: string): unknown {
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

/** Достаёт человекочитаемое сообщение из любого ответа бэкенда. */
function pickMessage(data: unknown): string | null {
  if (data == null) return null;
  if (typeof data === "string") {
    const s = data.trim();
    return s ? s : null;
  }
  if (typeof data !== "object") return null;

  const obj = data as Record<string, any>;
  const candidates: unknown[] = [
    obj.error?.message,
    obj.error?.detail,
    obj.error,
    obj.message,
    obj.detail,
    obj.msg,
  ];

  for (const c of candidates) {
    if (typeof c === "string" && c.trim()) return c;
    if (Array.isArray(c)) {
      const parts = c.map((x) =>
        typeof x === "string" ? x : (x?.msg ?? JSON.stringify(x)),
      );
      if (parts.length) return parts.join("; ");
    }
  }
  return null;
}

/** Читает тело ответа с ошибкой (не «съедая» его дважды). */
async function readErrorBody(res: Response): Promise<string | null> {
  const text = await res.text().catch(() => "");
  if (!text) return null;
  return pickMessage(safeJson(text)) ?? (text.trim().slice(0, 300) || null);
}

/** Понятный текст ошибки по HTTP-статусу. */
function httpErrorText(status: number, serverMsg: string | null): string {
  if (serverMsg && serverMsg.trim()) return serverMsg;
  if (status === 400) return "Некорректный запрос (400)";
  if (status === 404) return "Конвертация не найдена (404)";
  if (status === 413) return "Файл слишком большой (413)";
  if (status === 415) return "Неподдерживаемый формат файла (415)";
  if (status >= 500) return `Ошибка на сервере (${status})`;
  if (status >= 200 && status < 300) return "Сервер вернул ошибку вместо файла";
  return `Ошибка запроса (${status})`;
}

const NETWORK_ERROR = `Не удалось связаться с сервером ${API_BASE}. Проверьте, что бэкенд запущен.`;

/* ------------------------------------------------------------------ */
/*  Разметка информационных блоков                                     */
/* ------------------------------------------------------------------ */

function InfoBlock({ title, text, id }: { title: string; text: string; id: string }) {
  return (
    <section id={id} className="w-full max-w-[1000px] scroll-mt-8">
      <h2 className="font-normal text-[#D11E1E] text-2xl md:text-[32px]">{title}</h2>
      <div className="mt-1 ml-[11px] border-l-[3px] border-black bg-[#D9D9D9] px-4 py-[10px] text-xl md:text-2xl min-h-[100px] flex items-center whitespace-pre-line">
        {text}
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/*  Страница                                                           */
/* ------------------------------------------------------------------ */

export default function HomeRoute() {
  const [status, setStatus] = useState<Status>("idle");
  const [file, setFile] = useState<File | null>(null);
  const [loaded, setLoaded] = useState(0);
  const [errorMsg, setErrorMsg] = useState("");
  const [conversionId, setConversionId] = useState<string | null>(null);
  const [downloading, setDownloading] = useState(false);

  const inputRef = useRef<HTMLInputElement>(null);
  const xhrRef = useRef<XMLHttpRequest | null>(null);
  const pollRef = useRef<number | null>(null);
  const pollActiveRef = useRef(false);
  const aliveRef = useRef(true);

  /* --------------------------- поллинг --------------------------- */

  const stopPolling = () => {
    pollActiveRef.current = false;
    if (pollRef.current !== null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  const startPolling = (id: string) => {
    stopPolling();
    pollActiveRef.current = true;
    let inFlight = false;

    const tick = async () => {
      if (!pollActiveRef.current || inFlight) return;
      inFlight = true;

      try {
        const res = await fetch(
          `${API_BASE}/conversions/${encodeURIComponent(id)}`,
          { headers: { Accept: "application/json" }, cache: "no-store" },
        );

        if (!pollActiveRef.current) return;

        if (!res.ok) {
          const serverMsg = await readErrorBody(res);
          if (!pollActiveRef.current) return;
          stopPolling();
          setErrorMsg(httpErrorText(res.status, serverMsg));
          setStatus("error");
          return;
        }

        const data = safeJson(await res.text());
        if (!pollActiveRef.current) return;

        const raw =
          (data as any)?.status ?? (data as any)?.state ?? (data as any)?.result?.status ?? "";
        const s = String(raw).toLowerCase();

        if (FINAL_OK.has(s)) {
          stopPolling();
          setStatus("done");
          return;
        }

        if (FINAL_FAIL.has(s)) {
          stopPolling();
          setErrorMsg(pickMessage(data) ?? "Конвертация завершилась ошибкой");
          setStatus("error");
          return;
        }

        // processing / queued / pending — продолжаем ждать
      } catch {
        if (!pollActiveRef.current) return;
        stopPolling();
        setErrorMsg(NETWORK_ERROR);
        setStatus("error");
      } finally {
        inFlight = false;
      }
    };

    pollRef.current = window.setInterval(() => {
      void tick();
    }, POLL_INTERVAL_MS);

    // первый опрос — сразу, чтобы не ждать 2 секунды впустую
    void tick();
  };

  /* ------------------------- очистка ----------------------------- */

  useEffect(() => {
    aliveRef.current = true;
    return () => {
      aliveRef.current = false;
      stopPolling();
      xhrRef.current?.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /* ------------------------- выбор файла ------------------------- */

  const pick = (f: File | undefined | null) => {
    if (!f) return;

    const lower = f.name.toLowerCase();
    const okExt = ACCEPT.some((ext) => lower.endsWith(ext));

    if (!okExt) {
      stopPolling();
      xhrRef.current?.abort();
      setFile(f);
      setConversionId(null);
      setErrorMsg(`Неподдерживаемый формат файла. Разрешены: ${ACCEPT.join(", ")}`);
      setStatus("error");
      return;
    }

    stopPolling();
    xhrRef.current?.abort();
    setFile(f);
    setLoaded(0);
    setConversionId(null);
    setErrorMsg("");
    setStatus("ready");
  };

  /* ------------------------- загрузка ---------------------------- */

  const startUpload = () => {
    if (!file) return;

    setErrorMsg("");
    setLoaded(0);
    setStatus("loading");

    const form = new FormData();
    form.append("video", file);

    const xhr = new XMLHttpRequest();
    xhrRef.current = xhr;

    xhr.open("POST", `${API_BASE}/submit-video`);
    xhr.responseType = "text";

    xhr.upload.onprogress = (e) => {
      if (!aliveRef.current) return;
      if (e.lengthComputable) setLoaded(e.loaded);
    };

    xhr.onerror = () => {
      if (!aliveRef.current) return;
      setErrorMsg(NETWORK_ERROR);
      setStatus("error");
    };

    xhr.onabort = () => {
      /* компонент размонтирован — ничего не делаем */
    };

    xhr.onload = () => {
      if (!aliveRef.current) return;

      const httpStatus = xhr.status;
      const data = safeJson(xhr.responseText ?? "");
      const serverMsg = pickMessage(data);

      if (httpStatus < 200 || httpStatus >= 300) {
        setErrorMsg(
          httpErrorText(httpStatus, serverMsg ?? (xhr.responseText?.trim() || null)),
        );
        setStatus("error");
        return;
      }

      const id =
        (data as any)?.["conversion-id"] ??
        (data as any)?.conversion_id ??
        (data as any)?.conversionId ??
        (data as any)?.id;

      if (!id || typeof id !== "string") {
        setErrorMsg("Сервер не вернул conversion_id");
        setStatus("error");
        return;
      }

      setLoaded(file.size);
      setConversionId(id);
      startPolling(id);
    };

    xhr.send(form);
  };

  /* ------------------------- скачивание -------------------------- */

  const download = async () => {
    if (!conversionId || downloading) return;

    setDownloading(true);
    setErrorMsg("");

    try {
      const res = await fetch(
        `${API_BASE}/conversions/${encodeURIComponent(conversionId)}/result`,
        {
          headers: { Accept: "audio/midi, application/octet-stream, */*" },
          cache: "no-store",
        },
      );

      const ct = (res.headers.get("content-type") ?? "").toLowerCase();

      // Бэкенд может вернуть 200 + JSON с описанием ошибки вместо файла
      if (!res.ok || ct.includes("application/json")) {
        const serverMsg = await readErrorBody(res);
        if (!aliveRef.current) return;
        stopPolling();
        setErrorMsg(httpErrorText(res.status, serverMsg));
        setStatus("error");
        return;
      }

      const blob = await res.blob();
      if (!aliveRef.current) return;

      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "output.mid";
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      window.setTimeout(() => {
        setFile(null);
        setLoaded(0);
        setConversionId(null);
        if (inputRef.current) inputRef.current.value = '';
        setStatus('idle');
      }, 1500);
    } catch {
      if (!aliveRef.current) return;
      setErrorMsg(NETWORK_ERROR);
      setStatus("error");
    } finally {
      if (aliveRef.current) setDownloading(false);
    }
  };

  /* ------------------------- клик по кнопке ---------------------- */

  const onClick = () => {
    if (status === "done") {
      void download();
      return;
    }
    if (status === "ready") {
      startUpload();
      return;
    }
    if (status === "idle" || status === "error") {
      inputRef.current?.click();
    }
  };

  const bg =
    status === "done" ? "#9CCDCE" : status === "error" ? "#D0686A" : "#C9BDBD";
  const mb = (n: number) => (n / 1024 / 1024).toFixed(1);
  const busy = status === "loading" || status === "generating" || downloading;

  /* ------------------------------ UI ----------------------------- */

  return (
    <div className="min-h-screen bg-white text-black">
      <div className="mx-auto flex max-w-[1440px] flex-col items-center px-4 pb-20 pt-[60px]">
        <div className="flex h-[81px] w-[346px] max-w-full items-center justify-center bg-[#D9D9D9] text-[48px]">
          Guitar 67
        </div>

        <nav className="mt-[166px] flex gap-0 text-xl max-md:mt-16">
          <a href="#instruction" className="w-[150px] text-center">
            ИНСТРУКЦИЯ
          </a>
          <a href="#about" className="w-[150px] text-center">
            О НАС
          </a>
        </nav>

        <div className="mt-0 flex flex-col items-center gap-3 text-center">
          <h1 className="text-[40px] font-normal leading-tight md:text-[64px]">
            видео в midi
          </h1>
          <p className="text-lg md:text-2xl">
            превратим ваше видео игры на гитаре в midi-формат
          </p>
        </div>

        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT.join(",")}
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = ""; // чтобы можно было выбрать тот же файл повторно
            pick(f);
          }}
        />

        <button
          type="button"
          onClick={onClick}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            if (busy) return;
            pick(e.dataTransfer.files[0]);
          }}
          style={{ background: bg }}
          className="relative mt-[36px] flex min-h-[88px] w-[450px] max-w-full items-center rounded-[30px] border-2 border-black px-4 py-3 text-center"
        >
          {busy && (
            <IconLoader2
              size={48}
              className="mr-2 shrink-0 animate-spin text-[#0D99FF]"
            />
          )}
          <span className="flex flex-1 flex-col items-center">
            {status === "idle" && (
              <>
                <span className="text-2xl">выберите или перетащите файл</span>
                <span className="font-mono text-[15px]">
                  в формате .mp4, .mkv, .webm, .mov, .avi, .wmv
                </span>
              </>
            )}

            {status === "ready" && (
              <>
                <span className="break-all text-2xl">{file?.name}</span>
                <span className="font-mono text-2xl">
                  готово к <span className="text-[#0C7676]">загрузке</span>
                </span>
              </>
            )}

            {status === "loading" && (
              <>
                <span className="text-2xl">загрузка файла....</span>
                <span className="font-mono text-[15px]">
                  {mb(loaded)}/{mb(file?.size ?? 0)}mb
                </span>
              </>
            )}

            {status === "generating" && (
              <>
                <span className="text-2xl">обработка видео....</span>
                <span className="font-mono text-xl">это может занять пару минут</span>
              </>
            )}

            {status === "done" && (
              <>
                <span className="text-2xl">{downloading ? "скачивание…" : "готово!!"}</span>
                <span className="font-mono text-xl">
                  {downloading ? "получаем файл с сервера" : "скачать midi"}
                </span>
              </>
            )}

            {status === "error" && (
              <>
                <span className="text-2xl">ошибка :(</span>
                <span className="font-mono text-base break-words">
                  {errorMsg || "что-то пошло не так"}
                </span>
              </>
            )}
          </span>
        </button>

        <div className="mt-[300px] flex w-full flex-col items-start gap-6 px-0 md:pl-[86px] max-md:mt-24 max-md:items-center">
          <InfoBlock
            id="instruction"
            title="как пользоваться сервисом"
            text={"бла бла бла\nбла бла бла\nбла бла бал мяууум яууу"}
          />
          <InfoBlock
            id="about"
            title="о нас"
            text={"МЯУУУ МУ ЯМУРРРРРР МЯЯЯЯЯ мяу крутышки нубы йоуу хайп\nспасите"}
          />
        </div>
      </div>
    </div>
  );
}