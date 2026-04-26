"""
Sample Knowledge Base Generator
================================
Creates a realistic customer support PDF for NovaTech Solutions,
a fictional technology company. This serves as the knowledge base
that our RAG system will ingest and query against.

The content covers: products, billing, troubleshooting, policies,
and account management — typical categories in real support systems.
"""

from fpdf import FPDF
import os


def build_knowledge_base_pdf(output_path="knowledge_base/customer_support_kb.pdf"):
    """
    Generates a multi-page PDF containing customer support documentation
    for NovaTech Solutions. Each section represents a distinct support
    category that our intent classifier will route queries to.
    """

    # Make sure the output folder exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ----------------------------
    # Page 1: Company & Products
    # ----------------------------
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 15, "NovaTech Solutions", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_font("Helvetica", "I", 12)
    pdf.cell(0, 8, "Customer Support Knowledge Base", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.cell(0, 8, "Version 3.2 | Last Updated: April 2025", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(10)

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "1. About NovaTech Solutions", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    about_text = (
        "NovaTech Solutions is a technology company founded in 2019, headquartered in Bangalore, India. "
        "We specialize in building cloud-based productivity tools for small and medium businesses. "
        "Our mission is to make enterprise-grade technology accessible to growing companies at "
        "affordable price points. We currently serve over 50,000 businesses across 30 countries."
    )
    pdf.multi_cell(0, 6, about_text)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "2. Product Lineup", new_x="LMARGIN", new_y="NEXT")

    products = [
        {
            "name": "NovaDrive",
            "desc": (
                "NovaDrive is our flagship cloud storage solution offering secure file storage, "
                "sharing, and collaboration features. It includes automatic file versioning, "
                "end-to-end encryption, and real-time collaborative editing. Storage tiers range "
                "from 100GB (Starter) to unlimited (Enterprise). NovaDrive supports Windows, macOS, "
                "Linux, iOS, and Android platforms. The desktop sync client automatically keeps "
                "local folders in sync with the cloud. Maximum single file upload size is 15GB "
                "on Starter plans and 50GB on Professional and Enterprise plans."
            ),
        },
        {
            "name": "NovaChat",
            "desc": (
                "NovaChat is our team communication platform designed for remote and hybrid teams. "
                "It supports text messaging, voice calls, video conferencing (up to 200 participants), "
                "and screen sharing. Features include threaded conversations, message search across "
                "channels, file sharing up to 2GB per file, and integration with over 150 third-party "
                "applications including Slack, Microsoft Teams, Jira, and GitHub. NovaChat offers "
                "end-to-end encryption for all communications and complies with SOC 2 Type II "
                "and GDPR requirements."
            ),
        },
        {
            "name": "NovaBoard",
            "desc": (
                "NovaBoard is our project management tool that combines kanban boards, Gantt charts, "
                "sprint planning, and time tracking in a single interface. It supports agile "
                "methodologies with customizable workflows, automated status updates, and burndown "
                "charts. NovaBoard integrates natively with NovaDrive and NovaChat, enabling "
                "seamless file attachment and team communication within project tasks. The tool "
                "supports custom fields, formula columns, and automated notifications based on "
                "task state changes."
            ),
        },
    ]

    for product in products:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, product["name"], new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, product["desc"])
        pdf.ln(3)

    # ----------------------------
    # Page 2: Pricing & Billing
    # ----------------------------
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "3. Pricing and Subscription Plans", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)

    pricing_info = (
        "NovaTech offers three subscription tiers across all products:\n\n"
        "Starter Plan: Priced at Rs 499 per user per month (billed annually) or Rs 599 per user "
        "per month (billed monthly). Includes basic features, 100GB NovaDrive storage, "
        "NovaChat with up to 50 meeting participants, and NovaBoard with up to 5 projects. "
        "Email support with 48-hour response time is included.\n\n"
        "Professional Plan: Priced at Rs 999 per user per month (billed annually) or Rs 1199 "
        "per user per month (billed monthly). Includes all Starter features plus 1TB NovaDrive "
        "storage, NovaChat with up to 200 participants and recording capability, NovaBoard "
        "with unlimited projects and advanced analytics. Priority email and chat support with "
        "12-hour response time.\n\n"
        "Enterprise Plan: Custom pricing based on organization size and requirements. Includes "
        "unlimited storage, all Professional features, dedicated account manager, custom "
        "integrations, SLA guarantees (99.99% uptime), SAML SSO, and 24/7 phone support with "
        "1-hour response time for critical issues. Minimum commitment of 50 users."
    )
    pdf.multi_cell(0, 6, pricing_info)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "4. Billing and Payment Policies", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)

    billing_info = (
        "Payment Methods: We accept Visa, MasterCard, American Express, UPI, Net Banking, "
        "and wire transfers (Enterprise only). All prices are listed in Indian Rupees (INR) "
        "and applicable GST (18%) is added at checkout.\n\n"
        "Billing Cycle: Subscriptions renew automatically on the billing date. Annual plans "
        "are billed upfront for the full year. Monthly plans are billed on the same date each "
        "month. Users will receive a payment reminder email 7 days before the billing date.\n\n"
        "Refund Policy: We offer a 14-day money-back guarantee for new subscriptions. "
        "If you are not satisfied with our service within the first 14 days of purchase, "
        "you may request a full refund by contacting our billing team. Refunds are processed "
        "within 5 to 7 business days to the original payment method. After 14 days, refunds "
        "are not available, but you may cancel your subscription at any time to prevent "
        "future charges. Partial month refunds are not provided for monthly plans.\n\n"
        "Invoice Access: All invoices are available in your account dashboard under Settings "
        "then Billing then Invoice History. Invoices can be downloaded in PDF format and "
        "are also sent via email upon each successful payment."
    )
    pdf.multi_cell(0, 6, billing_info)

    # ----------------------------
    # Page 3: Troubleshooting
    # ----------------------------
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "5. Troubleshooting Guide", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)

    troubleshooting_sections = [
        {
            "title": "5.1 NovaDrive Sync Issues",
            "content": (
                "If NovaDrive is not syncing files properly, try the following steps:\n"
                "Step 1: Check your internet connection. NovaDrive requires a stable connection "
                "with at least 1 Mbps upload speed for normal operation.\n"
                "Step 2: Verify available storage space. If your cloud storage is full, syncing "
                "will pause. Check usage under NovaDrive Settings then Storage.\n"
                "Step 3: Restart the NovaDrive desktop client. Right-click the NovaDrive icon "
                "in the system tray and select Quit, then relaunch the application.\n"
                "Step 4: Check for file conflicts. If the same file was edited on multiple devices "
                "simultaneously, NovaDrive creates a conflict copy. Look for files marked with "
                "'(Conflict Copy)' in the filename.\n"
                "Step 5: Clear the local cache. Navigate to Settings then Advanced then Clear Cache "
                "in the desktop client. This forces a fresh sync from the cloud.\n"
                "If the issue persists after all steps, contact our technical support team with "
                "the sync log file located at AppData/NovaDrive/logs/sync.log on Windows."
            ),
        },
        {
            "title": "5.2 NovaChat Audio/Video Problems",
            "content": (
                "For audio or video issues during NovaChat calls:\n"
                "Step 1: Ensure your browser or desktop app has permission to access the microphone "
                "and camera. Check your OS privacy settings.\n"
                "Step 2: Test your audio device. Go to NovaChat Settings then Audio/Video then "
                "Run Audio Test to verify your microphone and speakers are working.\n"
                "Step 3: Check your network bandwidth. Video calls require minimum 2 Mbps download "
                "and 1 Mbps upload speed. Use our built-in network test at Settings then Network "
                "then Speed Test.\n"
                "Step 4: Disable browser extensions that may interfere with WebRTC (the technology "
                "behind video calls). Ad blockers and VPN extensions are common culprits.\n"
                "Step 5: If using the web version, try switching to Chrome or Edge browser as they "
                "have the best WebRTC support.\n"
                "Step 6: Update your NovaChat application to the latest version. Known audio issues "
                "were fixed in version 4.2.1 and later."
            ),
        },
        {
            "title": "5.3 NovaBoard Performance Issues",
            "content": (
                "If NovaBoard is loading slowly or becoming unresponsive:\n"
                "Step 1: Archive completed tasks. Boards with over 500 active tasks may experience "
                "slowdowns. Use Bulk Actions then Archive Completed to clean up.\n"
                "Step 2: Reduce the number of visible columns in kanban view. Each column loads "
                "all its cards, which impacts rendering time.\n"
                "Step 3: Disable real-time collaboration temporarily if you are working on a large "
                "board alone. Go to Board Settings then Collaboration then Pause Live Updates.\n"
                "Step 4: Clear browser cache and cookies if using the web version. Accumulated "
                "cached data can significantly slow down the application.\n"
                "Step 5: Check if any automation rules are creating loops. Go to Automations and "
                "review active rules for circular triggers."
            ),
        },
    ]

    for section in troubleshooting_sections:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, section["title"], new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, section["content"])
        pdf.ln(4)

    # ----------------------------
    # Page 4: Account Management
    # ----------------------------
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "6. Account Management", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)

    account_sections = [
        {
            "title": "6.1 Password Reset",
            "content": (
                "To reset your password:\n"
                "Step 1: Go to the login page and click Forgot Password.\n"
                "Step 2: Enter your registered email address.\n"
                "Step 3: You will receive a password reset link via email within 5 minutes. "
                "Check your spam folder if you do not see it in your inbox.\n"
                "Step 4: Click the reset link (valid for 24 hours) and set a new password.\n"
                "Password requirements: Minimum 8 characters, at least one uppercase letter, "
                "one lowercase letter, one number, and one special character.\n"
                "If you have two-factor authentication enabled, you will need to verify your "
                "identity using your authenticator app or backup codes after resetting your password.\n"
                "For enterprise accounts with SSO (Single Sign-On), password resets should be "
                "handled through your organization's identity provider (such as Okta or Azure AD)."
            ),
        },
        {
            "title": "6.2 Account Deletion",
            "content": (
                "To delete your NovaTech account:\n"
                "Step 1: Log into your account and go to Settings then Account then Delete Account.\n"
                "Step 2: You will be asked to confirm by typing DELETE in the confirmation box.\n"
                "Step 3: Your account will enter a 30-day deactivation period. During this time, "
                "you can reactivate your account by logging in and clicking Cancel Deletion.\n"
                "Step 4: After 30 days, all your data will be permanently deleted including files, "
                "messages, projects, and account information.\n"
                "Important: If you are the sole admin of an organization, you must transfer admin "
                "rights to another user before deleting your account. Data owned by the organization "
                "(shared files, channels, projects) will not be deleted with your personal account.\n"
                "For GDPR-related data deletion requests, please email privacy@novatech.com with "
                "your account email and we will process the request within 30 days."
            ),
        },
        {
            "title": "6.3 Two-Factor Authentication (2FA)",
            "content": (
                "NovaTech supports two-factor authentication for enhanced security:\n"
                "Setup: Go to Settings then Security then Enable 2FA. You can choose between "
                "an authenticator app (Google Authenticator, Authy) or SMS verification.\n"
                "Recommended: We strongly recommend using an authenticator app as it is more "
                "secure than SMS-based verification.\n"
                "Backup Codes: When you enable 2FA, you will receive 10 one-time backup codes. "
                "Store these securely as they can be used to access your account if you lose "
                "access to your authenticator device.\n"
                "Recovery: If you lose your 2FA device and have no backup codes, contact our "
                "support team with your registered email and a valid government-issued ID for "
                "identity verification. The recovery process takes 3 to 5 business days.\n"
                "Enterprise accounts can enforce mandatory 2FA for all users through the admin "
                "console under Organization Settings then Security Policies."
            ),
        },
    ]

    for section in account_sections:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, section["title"], new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, section["content"])
        pdf.ln(4)

    # ----------------------------
    # Page 5: Support Policies
    # ----------------------------
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "7. Support Contact Information", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)

    support_info = (
        "Email Support: support@novatech.com (all plans)\n"
        "Response times: Starter (48 hours), Professional (12 hours), Enterprise (1 hour for critical)\n\n"
        "Live Chat: Available on our website for Professional and Enterprise plans.\n"
        "Hours: Monday to Friday, 9 AM to 9 PM IST.\n\n"
        "Phone Support: Available for Enterprise plans only.\n"
        "Toll-free number: 1800-123-NOVA (1800-123-6682)\n"
        "Hours: 24/7 for critical issues, 9 AM to 6 PM IST for general inquiries.\n\n"
        "Community Forum: community.novatech.com\n"
        "Our community forum is open to all users. NovaTech engineers actively participate "
        "and answer questions. Best for general discussions and feature requests.\n\n"
        "Status Page: status.novatech.com\n"
        "Check real-time service status, planned maintenance windows, and incident reports."
    )
    pdf.multi_cell(0, 6, support_info)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "8. Service Level Agreement (SLA)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)

    sla_info = (
        "NovaTech guarantees the following uptime commitments:\n\n"
        "Starter Plan: 99.5% monthly uptime\n"
        "Professional Plan: 99.9% monthly uptime\n"
        "Enterprise Plan: 99.99% monthly uptime\n\n"
        "Uptime is measured across all NovaTech services (NovaDrive, NovaChat, NovaBoard) "
        "and excludes scheduled maintenance windows.\n\n"
        "If the uptime guarantee is not met, affected customers are eligible for service "
        "credits as follows:\n"
        "Less than guaranteed but above 99%: 10% credit on next month's bill\n"
        "Between 95% and 99%: 25% credit on next month's bill\n"
        "Below 95%: 50% credit on next month's bill\n\n"
        "Service credits must be requested within 30 days of the incident by contacting "
        "billing@novatech.com with the subject line 'SLA Credit Request' and including "
        "the affected dates and services."
    )
    pdf.multi_cell(0, 6, sla_info)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "9. Data Privacy and Security", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)

    privacy_info = (
        "NovaTech is committed to protecting your data:\n\n"
        "Encryption: All data is encrypted at rest using AES-256 and in transit using TLS 1.3.\n\n"
        "Data Centers: Our primary data centers are located in Mumbai (India), Frankfurt (Germany), "
        "and Virginia (USA). Enterprise customers can choose their preferred data residency region.\n\n"
        "Compliance: NovaTech complies with GDPR, SOC 2 Type II, ISO 27001, and India's Digital "
        "Personal Data Protection Act (DPDPA) 2023.\n\n"
        "Data Backups: All customer data is backed up every 6 hours with 30-day retention. "
        "Enterprise customers can request on-demand backups and custom retention policies.\n\n"
        "Access Control: NovaTech employees access customer data only when required for support "
        "purposes and with explicit customer consent. All access is logged and audited.\n\n"
        "Bug Bounty: We operate a responsible disclosure program. Security researchers can report "
        "vulnerabilities to security@novatech.com. Valid reports are rewarded with bounties "
        "ranging from Rs 5,000 to Rs 5,00,000 depending on severity."
    )
    pdf.multi_cell(0, 6, privacy_info)

    # ----------------------------
    # Page 6: FAQ
    # ----------------------------
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "10. Frequently Asked Questions", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)

    faqs = [
        {
            "q": "Can I upgrade or downgrade my plan at any time?",
            "a": (
                "Yes. You can upgrade your plan at any time from Settings then Billing then "
                "Change Plan. The price difference is prorated for the remaining billing period. "
                "Downgrades take effect at the start of the next billing cycle. When downgrading, "
                "ensure your usage is within the limits of the new plan (for example, reduce "
                "storage usage below 100GB before downgrading to Starter from Professional)."
            ),
        },
        {
            "q": "How do I add more users to my organization?",
            "a": (
                "Organization admins can add users from the Admin Console then User Management "
                "then Invite Users. Enter the email addresses of new users and select their role "
                "(Admin, Member, or Guest). New users will receive an invitation email. Each "
                "additional user is charged at your current plan rate, prorated from the date "
                "of addition."
            ),
        },
        {
            "q": "Is there a free trial available?",
            "a": (
                "Yes, NovaTech offers a 30-day free trial of the Professional plan with no "
                "credit card required. During the trial, you have access to all Professional "
                "features including 1TB storage, advanced analytics, and priority support. "
                "At the end of the trial, you can choose to subscribe to any plan or your "
                "account will automatically convert to a limited free tier with 5GB storage."
            ),
        },
        {
            "q": "What happens to my data if I cancel my subscription?",
            "a": (
                "When you cancel, your account remains active until the end of the current "
                "billing period. After that, your account enters a 90-day grace period during "
                "which you can still access and download your data but cannot upload new files "
                "or create new projects. After 90 days, your data is permanently deleted. We "
                "send reminder emails at 60 days, 30 days, and 7 days before deletion."
            ),
        },
        {
            "q": "Does NovaTech offer educational or nonprofit discounts?",
            "a": (
                "Yes. We offer 50% discount on Professional plans for verified educational "
                "institutions and registered nonprofits. Apply through our website at "
                "novatech.com/education or novatech.com/nonprofit with valid documentation. "
                "Applications are reviewed within 5 business days. Student accounts with "
                "a valid .edu email address receive a free Professional plan."
            ),
        },
        {
            "q": "How do I export my data from NovaTech?",
            "a": (
                "You can export your data anytime from Settings then Account then Export Data. "
                "NovaDrive files are exported in their original format. NovaChat messages are "
                "exported as JSON files. NovaBoard projects can be exported as CSV or JSON. "
                "The export process may take up to 24 hours depending on data volume. You will "
                "receive an email with a download link when the export is ready. The download "
                "link remains active for 7 days."
            ),
        },
    ]

    for faq in faqs:
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(0, 6, "Q: " + faq["q"], new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, "A: " + faq["a"], new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)

    # Save the final PDF
    pdf.output(output_path)
    print(f"Knowledge base PDF created at: {output_path}")
    return output_path


if __name__ == "__main__":
    build_knowledge_base_pdf()
