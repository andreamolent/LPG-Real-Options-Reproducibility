# Recupero documentale — valutazione economica storica K12

Esperimento identificato: **sessione 55**, otto valutazioni pilota F1 effettuate con i quattro fit K=12 della sessione 26, senza nuova calibrazione. Fonte primaria: `GPL_progetto_completo_ripartenza_sessione67.zip`, percorsi interni conservati senza modifiche. Copie di riscontro: `GPL_ripartenza78_essenziale.zip` e `GPL_materiale_redazionale82.zip` (percorso e confronto byte per byte nel registro `PROVENIENZA.csv`). Non si tratta di una nuova valutazione.

## File essenziali
- `session55/matched55.py`: lanciatore effettivo, legge `matched_K12_parameters55.csv`, sostituisce `regions54.param` con `Params(r.a,r.b,r.c,r.rho,r.kappa,r.xi)` e passa intensità/SD dei salti.
- `session55/matched_K12_parameters55.csv`: coefficienti annualizzati ORIGINALI, F0/F1; solo F1 è usata dagli otto job. `recover55.py` documenta come furono ottenuti dai fit `session26/jumpmulti_*_12.csv`, qui inclusi unicamente per la tracciabilità (nessuna ricerca o stima nuova dei fit). `shape` è riportato ma non passato come campo separato a Params; xi è già ricavato da kappa e shape. BIC e altri metadati non entrano nel solver. Il file `params_recent.csv` K24 serve agli import storici; non determina i parametri della valutazione matched.
- `session55/jobs55.py`, `jobs55.log`, otto `.exit`: lancio e stati di uscita.
- `session55/matched_values55.csv`: tabella aggregata originale; otto `meta_matched_*.csv`, `matched_*.log` e `region_matched_*.npz`: risultati originali a piena precisione, incluse superfici di valore e margine (e rinnovo dove disponibile).
- `session54/regions54.py`, `jump54.py`: valutazione, configurazione e stencil positivo simmetrico dei salti. `session53/calibration53.py`, `session50/calibration50.py`: scenario central53. `session41/calendar_solver.py`: Bellman e scadenze. Altri sorgenti di supporto conservati nelle directory storiche.
- `session13/initial_curve.csv`, `session15/monthly_clean.csv`: input effettivi della curva e dei prezzi; non occorre il workbook Bloomberg per documentare questo confronto.
- `session55/build_manuscript55.py`, `manuscript55.tex`, `session56/manuscript56.tex`, `REVIEW55.md`, `EMPIRICAL55.md`: provenienza redazionale. Il builder storico legge gli otto file meta e verifica gli exit; qui conservato come evidenza, non rilanciato.
- `VERIFICATION.md`, `VERIFICATION_RUNS.csv`, `PROVENIENZA.csv`, `SHA256SUMS.txt`: nuovi documenti di audit, non output storici.

Il pacchetto è selettivo, non sostituisce il backup cumulativo. I sorgenti sono conservati con i loro percorsi per agevolare l'ispezione; non si dichiara che ogni script storico sia eseguibile senza gli altri materiali delle sessioni originarie. Nessuna ricalibrazione, nessun solver e nessun nuovo esperimento sono stati eseguiti. Le superfici NPZ sono state soltanto lette. Non sono inclusi gli operatori binari di produzione o checkpoint voluminosi.
