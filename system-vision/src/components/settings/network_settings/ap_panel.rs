// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

use crate::api;
use crate::api::ApStatus;
use crate::components::common::access_point::passphrase_is_valid;
use crate::components::common::reply_order::ReplyOrder;
use crate::i18n::*;
use leptos::prelude::*;
use leptos::task::spawn_local;

/// How often the panel re-reads the access point while it is on screen:
/// remote cameras come and go without any event.
const POLL_MS: i32 = 3_000;

/// The device's own Wi-Fi access point, for a remote camera with no router.
///
/// Starting it takes the radio off the Wi-Fi network, so the panel says so
/// before the button and refuses to offer it without a wired link. The
/// passphrase lives in this component only: a reload means typing it again.
/// The channel list is the device's live one (the regulatory flags move), and
/// automatic, the default, leaves the choice to the device.
#[component]
pub(super) fn AccessPointPanel(
    refresh_network: ReadSignal<u32>,
    set_error_msg: WriteSignal<String>,
    set_success_msg: WriteSignal<String>,
) -> impl IntoView {
    let i18n = use_i18n();
    let status = RwSignal::new(None::<ApStatus>);
    let (passphrase, set_passphrase) = signal(String::new());
    // 0 = automatic: the device picks a channel it may start on right now.
    let (channel, set_channel) = signal(0u32);
    let (busy, set_busy) = signal(false);

    // Writes after an `.await` use the `try_*` variants: the panel can be gone
    // by the time an answer arrives.
    let order = StoredValue::new(ReplyOrder::default());
    let reload = move || {
        let Some(request) = order.try_update_value(ReplyOrder::ask) else {
            return;
        };
        spawn_local(async move {
            if let Ok(st) = api::get_ap_status().await
                && order.try_update_value(|o| o.accept(request)) == Some(true)
            {
                let _ = status.try_set(Some(st));
            }
        });
    };

    Effect::new(move |_| {
        let _ = refresh_network.get();
        reload();
    });
    let handle = set_interval_with_handle(reload, std::time::Duration::from_millis(POLL_MS as u64));
    on_cleanup(move || {
        if let Ok(handle) = handle {
            handle.clear();
        }
    });

    let start = move |_| {
        let locale = i18n.get_locale_untracked();
        let secret = passphrase.get_untracked();
        if !passphrase_is_valid(&secret) {
            set_error_msg.set(td_string!(locale, settings::ap_passphrase_invalid).to_string());
            return;
        }
        set_busy.set(true);
        let channel = channel.get_untracked();
        spawn_local(async move {
            match api::start_ap(secret, channel).await {
                Ok(resp) if resp.success => {
                    let _ = set_passphrase.try_set(String::new());
                    let _ = set_success_msg.try_set(resp.message);
                }
                Ok(resp) => {
                    let _ = set_error_msg.try_set(resp.message);
                }
                Err(e) => {
                    let _ = set_error_msg
                        .try_set(td_string!(locale, settings::ap_start_failed, err = e));
                }
            }
            let _ = set_busy.try_set(false);
            reload();
        });
    };

    let stop = move |_| {
        let locale = i18n.get_locale_untracked();
        set_busy.set(true);
        spawn_local(async move {
            match api::stop_ap().await {
                Ok(resp) if resp.success => {
                    let _ = set_success_msg.try_set(resp.message);
                }
                Ok(resp) => {
                    let _ = set_error_msg.try_set(resp.message);
                }
                Err(e) => {
                    let _ = set_error_msg
                        .try_set(td_string!(locale, settings::ap_stop_failed, err = e));
                }
            }
            let _ = set_busy.try_set(false);
            reload();
        });
    };

    view! {
        <div class="flex flex-col gap-3">
            {move || match status.get() {
                None => view! { <div class="text-sm ui-muted">{t!(i18n, common::loading)}</div> }.into_any(),
                Some(st) if st.active => view! {
                    <div class="ui-row ui-row-wrap">
                        <span class="ui-label-xs">{t!(i18n, settings::ap_network)}</span>
                        <span class="ui-badge ui-badge-success">{t!(i18n, settings::ap_active)}</span>
                        <span class="ui-value min-w-0 break-all text-xs font-mono">{st.ssid.clone()}</span>
                    </div>
                    <div class="ui-row ui-row-wrap">
                        <span class="ui-label-xs">{t!(i18n, settings::ap_device_address)}</span>
                        <span class="ui-value text-xs font-mono">{format!("{}/{}", st.address, st.prefix)}</span>
                        <span class="ui-muted text-xs">{format!("{} MHz", st.frequency_mhz)}</span>
                    </div>
                    <div class="flex flex-col gap-1">
                        <span class="ui-label-xs">{t!(i18n, settings::ap_stations)}</span>
                        {if st.stations.is_empty() {
                            view! { <p class="ui-help">{t!(i18n, settings::ap_no_stations)}</p> }.into_any()
                        } else {
                            st.stations.iter().map(|sta| {
                                let address = if sta.address.is_empty() {
                                    t_string!(i18n, settings::ap_lease_pending).to_string()
                                } else {
                                    sta.address.clone()
                                };
                                view! {
                                    <div class="ui-row ui-row-wrap">
                                        <span class="ui-value text-xs font-mono">{address}</span>
                                        <span class="ui-muted text-xs">{sta.hostname.clone()}</span>
                                        <span class="ui-muted text-xs">{format!("{} dBm", sta.signal)}</span>
                                    </div>
                                }
                            }).collect_view().into_any()
                        }}
                    </div>
                    <p class="ui-help">{t!(i18n, settings::ap_camera_hint)}</p>
                    <button
                        class="ui-button ui-button-danger ui-button-xs w-full"
                        disabled=move || busy.get()
                        on:click=stop
                    >
                        {t!(i18n, settings::ap_stop)}
                    </button>
                }.into_any(),
                Some(st) => view! {
                    <div class="ui-alert ui-alert-warning text-xs">
                        {t!(i18n, settings::ap_warning)}
                    </div>
                    <div class="ui-row ui-row-wrap">
                        <span class="ui-label-xs">{t!(i18n, settings::ap_network)}</span>
                        <span class="ui-value min-w-0 break-all text-xs font-mono">{st.ssid.clone()}</span>
                    </div>
                    <div class="ui-row ui-row-wrap">
                        <span class="ui-label-xs">{t!(i18n, settings::ap_wired_link)}</span>
                        <span class=if st.wired_ready { "ui-badge ui-badge-success" } else { "ui-badge ui-badge-danger" }>
                            {if st.wired_ready {
                                t_string!(i18n, settings::ap_wired_ready)
                            } else {
                                t_string!(i18n, settings::ap_wired_missing)
                            }}
                        </span>
                    </div>
                    <input
                        type="password"
                        class="ui-input ui-input-sm"
                        autocomplete="new-password"
                        placeholder=move || t_string!(i18n, settings::ap_passphrase)
                        prop:value=move || passphrase.get()
                        on:input=move |ev| set_passphrase.set(event_target_value(&ev))
                    />
                    <div class="ui-row ui-row-wrap">
                        <span class="ui-label-xs">{t!(i18n, settings::ap_channel)}</span>
                        <select
                            class="ui-select cursor-pointer"
                            on:change=move |ev| {
                                if let Ok(ch) = event_target_value(&ev).parse::<u32>() {
                                    set_channel.set(ch);
                                }
                            }
                        >
                            <option value="0" selected=move || channel.get() == 0>
                                {t!(i18n, settings::ap_channel_auto)}
                            </option>
                            {st.channels.iter().map(|ch| {
                                let ch = *ch;
                                view! {
                                    <option value=ch.to_string() selected=move || channel.get() == ch>
                                        {ch.to_string()}
                                    </option>
                                }
                            }).collect_view()}
                        </select>
                    </div>
                    {(!st.message.is_empty()).then(|| view! {
                        <p class="ui-help">{st.message.clone()}</p>
                    })}
                    <button
                        class="ui-button ui-button-primary ui-button-xs w-full"
                        disabled=move || busy.get() || !st.wired_ready
                        on:click=start
                    >
                        {move || if busy.get() {
                            t_string!(i18n, settings::ap_starting)
                        } else {
                            t_string!(i18n, settings::ap_start)
                        }}
                    </button>
                }.into_any(),
            }}
        </div>
    }
}
