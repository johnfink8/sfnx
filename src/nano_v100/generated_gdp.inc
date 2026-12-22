// Included inside gdp_core_pf for a pair of prompt chunks.
if (pass.second) wait(pass.history);
prepare();
save_history();
if (!pass.second) signal(pass.history);
if (pass.second) wait(pass.state);
recur();
if (!pass.second) signal(pass.state);
project();
