
        st.download_button("Download CSV", pricing.to_csv(index=False),
                           "pricing_recommendations.csv","text/csv")
    except Exception as e:
        st.error(f"Pricing error: {e}")
    footer()


# ════════════════════════════════════════════════════════════